import torch
import os
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from tqdm import tqdm


def compute_policy_loss(p_logits, p_target):
    # Compute policy and invalid position losses
    batch_size = p_target.size(0)
    device = p_target.device

    # Valid position loss
    valid_mask = p_target >= 0

    num_valid_per_sample = valid_mask.sum(dim=1)
    max_valid = num_valid_per_sample.max().item()

    if max_valid == 0:
        ce_loss = torch.tensor(0.0, device=device)
    else:
        batch_targets = torch.zeros(batch_size, max_valid, dtype=torch.long, device=device)
        batch_step_indices = torch.zeros(batch_size, max_valid, dtype=torch.long, device=device)
        batch_valid_mask = torch.zeros(batch_size, max_valid, dtype=torch.bool, device=device)

        for b in range(batch_size):
            valid_positions = (p_target[b] >= 0).nonzero(as_tuple=True)[0]
            if len(valid_positions) == 0:
                continue

            valid_p_values = p_target[b][valid_positions]
            sorted_indices = torch.argsort(valid_p_values)

            n_valid = len(valid_positions)
            for step_idx, pos_idx in enumerate(sorted_indices):
                position = valid_positions[pos_idx]
                batch_targets[b, step_idx] = position
                batch_step_indices[b, step_idx] = step_idx
                batch_valid_mask[b, step_idx] = True

        b_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, max_valid)

        selected_logits = p_logits[b_indices, batch_step_indices]

        selected_logits_flat = selected_logits.reshape(batch_size * max_valid, 15)
        targets_flat = batch_targets.reshape(batch_size * max_valid)
        valid_mask_flat = batch_valid_mask.reshape(batch_size * max_valid)

        ce_losses = F.cross_entropy(selected_logits_flat, targets_flat, reduction='none')

        valid_ce_losses = ce_losses[valid_mask_flat]

        if valid_ce_losses.numel() > 0:
            ce_loss = valid_ce_losses.mean()
        else:
            ce_loss = torch.tensor(0.0, device=device)

    # Invalid position loss
    invalid_mask = (p_target < 0)
    invalid_mask_expanded = invalid_mask.unsqueeze(1).expand_as(p_logits)
    invalid_logits = p_logits[invalid_mask_expanded]

    if invalid_logits.numel() > 0:
        invalid_loss = F.relu(invalid_logits).mean()
    else:
        invalid_loss = torch.tensor(0.0, device=device)

    return ce_loss, invalid_loss


def compute_sequence_accuracy(p_logits, p_target, i_pred=None, use_pred_mask=False, i_threshold=0.5):
    # Compute sequence accuracy
    batch_size = p_target.size(0)
    correct_count = 0

    for b in range(batch_size):
        valid_mask = p_target[b] >= 0
        valid_positions = valid_mask.nonzero(as_tuple=True)[0]

        if len(valid_positions) == 0:
            correct_count += 1
            continue

        # Ground truth sequence
        valid_p_values = p_target[b][valid_positions]
        gt_order = torch.argsort(valid_p_values)
        gt_sequence = valid_positions[gt_order].cpu().numpy()

        # Predicted sequence
        pred_sequence = []
        used_mask = torch.zeros(15, dtype=torch.bool, device=p_logits.device)

        if use_pred_mask and i_pred is not None:
            i_pred_prob = torch.sigmoid(i_pred[b])
            valid_positions_mask = i_pred_prob > i_threshold
        else:
            valid_positions_mask = None

        for step in range(len(valid_positions)):
            step_logits = p_logits[b, step].clone()

            step_logits[used_mask] = -1e9

            if valid_positions_mask is not None:
                step_logits[~valid_positions_mask] = -1e9

            pred_pos = torch.argmax(step_logits).item()

            if valid_positions_mask is not None:
                if not valid_positions_mask[pred_pos] or used_mask[pred_pos]:
                    break

            pred_sequence.append(pred_pos)
            used_mask[pred_pos] = True

        if np.array_equal(pred_sequence, gt_sequence):
            correct_count += 1

    return correct_count / batch_size


def train_one_epoch_rl(model, dataloader, train_samples, len_train_batch,
                       optimizer, device, epoch, writer=None,
                       loss_weight_policy=1.0, loss_weight_i=1.0, loss_weight_k=1.0,
                       loss_weight_invalid=0.5):
    # Train one epoch
    model.train()
    running_loss = 0.0
    running_loss_policy = 0.0
    running_loss_invalid = 0.0
    running_loss_i = 0.0
    running_loss_k = 0.0

    progress_bar = tqdm(
        dataloader,
        total=len_train_batch,
        desc=f"Epoch {epoch + 1} [Train]",
        unit="batch",
        ncols=120,
        leave=False
    )

    for img, is_e, p, k, img_path in progress_bar:
        img = img.to(device)
        k, p, is_e = k.to(device), p.to(device), is_e.to(device)

        optimizer.zero_grad()

        # Forward pass
        p_logits, i_pred, k_pred = model(img)

        # Compute losses
        loss_policy, loss_invalid = compute_policy_loss(p_logits, p)
        loss_i = F.binary_cross_entropy_with_logits(i_pred, is_e)
        loss_k = F.l1_loss(k_pred, k)

        loss = (loss_weight_policy * loss_policy +
                loss_weight_invalid * loss_invalid +
                loss_weight_i * loss_i +
                loss_weight_k * loss_k)

        loss.backward()
        optimizer.step()

        # Accumulate losses
        batch_size = img.size(0)
        running_loss += loss.item() * batch_size
        running_loss_policy += loss_policy.item() * batch_size
        running_loss_invalid += loss_invalid.item() * batch_size
        running_loss_i += loss_i.item() * batch_size
        running_loss_k += loss_k.item() * batch_size

        progress_bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "p": f"{loss_policy.item():.4f}",
            "inv": f"{loss_invalid.item():.4f}",
            "i": f"{loss_i.item():.4f}",
            "k": f"{loss_k.item():.4f}"
        })

    # Average losses
    epoch_loss = running_loss / train_samples
    epoch_loss_policy = running_loss_policy / train_samples
    epoch_loss_invalid = running_loss_invalid / train_samples
    epoch_loss_i = running_loss_i / train_samples
    epoch_loss_k = running_loss_k / train_samples

    if writer is not None:
        writer.add_scalar('Loss/Train_Total', epoch_loss, epoch)
        writer.add_scalar('Loss/Train_Policy', epoch_loss_policy, epoch)
        writer.add_scalar('Loss/Train_Invalid', epoch_loss_invalid, epoch)
        writer.add_scalar('Loss/Train_I', epoch_loss_i, epoch)
        writer.add_scalar('Loss/Train_K', epoch_loss_k, epoch)

    return epoch_loss, epoch_loss_policy, epoch_loss_invalid, epoch_loss_i, epoch_loss_k


def validate_rl(model, dataloader, test_samples, len_test_batch,
                device, epoch, writer=None,
                loss_weight_policy=1.0, loss_weight_i=1.0, loss_weight_k=1.0,
                loss_weight_invalid=0.5, use_pred_mask=False, i_threshold=0.5):
    # Validate model
    model.eval()
    running_loss = 0.0
    running_loss_policy = 0.0
    running_loss_invalid = 0.0
    running_loss_i = 0.0
    running_loss_k = 0.0
    running_accuracy = 0.0
0
    with torch.no_grad():
        for img, is_e, p, k, img_path in dataloader:
            img = img.to(device)
            k, p, is_e = k.to(device), p.to(device), is_e.to(device)

            # Forward pass
            p_logits, i_pred, k_pred = model(img)

            # Compute losses
            loss_policy, loss_invalid = compute_policy_loss(p_logits, p)
            loss_i = F.binary_cross_entropy_with_logits(i_pred, is_e)
            loss_k = F.l1_loss(k_pred, k)

            loss = (loss_weight_policy * loss_policy +
                    loss_weight_invalid * loss_invalid +
                    loss_weight_i * loss_i +
                    loss_weight_k * loss_k)

            # Compute accuracy
            batch_accuracy = compute_sequence_accuracy(
                p_logits, p, i_pred=i_pred,
                use_pred_mask=use_pred_mask,
                i_threshold=i_threshold
            )

            batch_size = img.size(0)
            running_loss += loss.item() * batch_size
            running_loss_policy += loss_policy.item() * batch_size
            running_loss_invalid += loss_invalid.item() * batch_size
            running_loss_i += loss_i.item() * batch_size
            running_loss_k += loss_k.item() * batch_size
            running_accuracy += batch_accuracy * batch_size

    # Average metrics
    epoch_loss = running_loss / test_samples
    epoch_loss_policy = running_loss_policy / test_samples
    epoch_loss_invalid = running_loss_invalid / test_samples
    epoch_loss_i = running_loss_i / test_samples
    epoch_loss_k = running_loss_k / test_samples
    epoch_accuracy = running_accuracy / test_samples

    if writer is not None:
        writer.add_scalar('Loss/Val_Total', epoch_loss, epoch)
        writer.add_scalar('Loss/Val_Policy', epoch_loss_policy, epoch)
        writer.add_scalar('Loss/Val_Invalid', epoch_loss_invalid, epoch)
        writer.add_scalar('Loss/Val_I', epoch_loss_i, epoch)
        writer.add_scalar('Loss/Val_K', epoch_loss_k, epoch)

        if use_pred_mask:
            writer.add_scalar('Accuracy/Sequence_PredMask', epoch_accuracy, epoch)
        else:
            writer.add_scalar('Accuracy/Sequence_GTMask', epoch_accuracy, epoch)

    return epoch_loss, epoch_accuracy, epoch_loss_policy, epoch_loss_invalid, epoch_loss_i, epoch_loss_k


def plot_metrics_rl(epoch_nums, train_losses, val_losses, accuracies,
                    policy_losses, invalid_losses, i_losses, k_losses, log_dir):
    # Plot training metrics
    plt.figure(figsize=(18, 10))

    plt.subplot(2, 4, 1)
    plt.plot(epoch_nums, train_losses, label='Train Loss', color='blue')
    plt.plot(epoch_nums, val_losses, label='Val Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Total Loss')
    plt.grid(True)

    plt.subplot(2, 4, 2)
    plt.plot(epoch_nums, accuracies, label='Sequence Accuracy', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Sequence Accuracy (Pred Mask)')
    plt.grid(True)

    plt.subplot(2, 4, 3)
    plt.plot(epoch_nums, policy_losses, label='Policy Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Policy Loss')
    plt.grid(True)

    plt.subplot(2, 4, 4)
    plt.plot(epoch_nums, invalid_losses, label='Invalid Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Invalid Position Loss')
    plt.grid(True)

    plt.subplot(2, 4, 5)
    plt.plot(epoch_nums, i_losses, label='I Loss', color='purple')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('I Loss (Binary)')
    plt.grid(True)

    plt.subplot(2, 4, 6)
    plt.plot(epoch_nums, k_losses, label='K Loss', color='brown')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('K Loss (Regression)')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'training_progress_rl.png'), dpi=150)
    plt.close()
