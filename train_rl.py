import os
import time
import math
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from models.model import ImageToParamsNetRL, count_parameters
from utils.io_utils import mkdir
from utils.train_utils_rl2 import (
    train_one_epoch_rl,
    validate_rl,
    plot_metrics_rl
)
from parquet2tar_load2 import build_all_wds_loader
# Hyperparameters
batch_size = 200
num_epochs = 200
lr = 1e-4
patience = 30

# Resume configuration
resume_from = None
resume_checkpoint = 'latest_model.pth'

# Loss weights
loss_weight_policy = 1.0
loss_weight_invalid = 0.5
loss_weight_i = 1.0
loss_weight_k = 2.0

# Accuracy configuration
use_pred_mask = True
i_threshold = 0.5


def create_new_run_directory(base_dir='runs_rl/'):
    # Create a new run directory
    os.makedirs(base_dir, exist_ok=True)
    existing_runs = [d for d in os.listdir(base_dir) if d.startswith('run')]
    run_number = len(existing_runs) + 1
    run_dir = os.path.join(base_dir, f'run{run_number}')
    mkdir(run_dir)
    return run_dir


def load_checkpoint(checkpoint_path, model, optimizer, scheduler=None):
    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint.get('val_loss', float('inf'))

    history = {
        'epoch_nums': checkpoint.get('epoch_nums', []),
        'train_losses': checkpoint.get('train_losses', []),
        'val_losses': checkpoint.get('val_losses', []),
        'accuracies': checkpoint.get('accuracies', []),
        'policy_losses': checkpoint.get('policy_losses', []),
        'invalid_losses': checkpoint.get('invalid_losses', []),
        'i_losses': checkpoint.get('i_losses', []),
        'k_losses': checkpoint.get('k_losses', []),
    }

    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    print(f"Checkpoint loaded successfully!")
    print(f"Resuming from epoch {start_epoch}")
    print(f"Best validation loss so far: {best_val_loss:.4f}")

    return start_epoch, best_val_loss, history


def print_run_summary(log_print, model, train_samples, test_samples,
                      optimizer, device, resume_info=None):
    # Print training summary
    log_print("-" * 70)
    log_print("Reinforcement Learning Training Summary")
    log_print("-" * 70)

    if resume_info is not None:
        log_print(f"RESUMING TRAINING from {resume_info['checkpoint_path']}")
        log_print(f"Starting from epoch : {resume_info['start_epoch']}")
        log_print(f"Best val loss so far: {resume_info['best_val_loss']:.4f}")
        log_print("")

    log_print(f"Train samples        : {train_samples}")
    log_print(f"Test samples         : {test_samples}")
    log_print("")
    log_print(f"Device               : {device}")
    if torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(0)
        log_print(f"CUDA device          : {gpu_props.name} "
                  f"({gpu_props.total_memory / 1024 ** 3:.1f} GB)")
    log_print("")
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)
    log_print(f"Model                : {model.__class__.__name__}")
    log_print(f"Total params         : {total_params:,}")
    log_print(f"Trainable params     : {trainable_params:,}")
    log_print(f"Optimizer            : {optimizer.__class__.__name__} (lr={lr})")
    log_print("")
    log_print("Hyperparameters")
    log_print(f"  batch_size         : {batch_size}")
    log_print(f"  num_epochs         : {num_epochs}")
    log_print(f"  patience           : {patience}")
    log_print(f"  loss_weight_policy : {loss_weight_policy}")
    log_print(f"  loss_weight_invalid: {loss_weight_invalid}")
    log_print(f"  loss_weight_i      : {loss_weight_i}")
    log_print(f"  loss_weight_k      : {loss_weight_k}")
    log_print("")
    log_print("Accuracy Calculation")
    log_print(
        f"  use_pred_mask      : {use_pred_mask} {'(Using predicted I-mask)' if use_pred_mask else '(Using GT mask)'}")
    log_print(f"  i_threshold        : {i_threshold}")
    log_print("-" * 70)
    log_print("")


def main():
    # Initialize directories and logs
    if resume_from is not None:
        run_dir = resume_from
        if not os.path.exists(run_dir):
            raise ValueError(f"Resume directory does not exist: {run_dir}")
        log_file_path = os.path.join(run_dir, 'training_log.txt')
        log_file = open(log_file_path, 'a', encoding='utf-8')
        print(f"\n{'=' * 70}")
        print(f"RESUMING TRAINING FROM: {run_dir}")
        print(f"{'=' * 70}\n")
    else:
        run_dir = create_new_run_directory()
        log_file_path = os.path.join(run_dir, 'training_log.txt')
        log_file = open(log_file_path, 'w', encoding='utf-8')

    def log_print(*args, **kwargs):
        print(*args, **kwargs)
        print(*args, **kwargs, file=log_file)
        log_file.flush()

    # Load datasets
    log_print("Loading training data...")
    train_loader, train_samples = build_all_wds_loader(
        "./datasets/train_Fourth",
        batch_size=batch_size,
        num_workers=8,
        shuffle_shards=20,


        shuffle_samples=10000
    )
    len_train_batch = math.ceil(train_samples / batch_size) if train_samples else 0

    log_print("Loading test data...")
    test_loader, test_samples = build_all_wds_loader(
        "./datasets/test_Fourth",
        batch_size=batch_size,
        num_workers=1,
        shuffle_shards=False,
        shuffle_samples=1,
        drop_last=False
    )
    len_test_batch = math.ceil(test_samples / batch_size) if test_samples else 0

    # Initialize model and optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ImageToParamsNetRL(pretrained=True, dropout_p=0.3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )

    # Initialize training state
    start_epoch = 0
    best_val_loss = float('inf')
    no_improve_count = 0

    epoch_nums = []
    train_losses = []
    val_losses = []
    accuracies = []
    policy_losses = []
    invalid_losses = []
    i_losses = []
    k_losses = []

    resume_info = None

    if resume_from is not None:
        checkpoint_path = os.path.join(run_dir, 'ckpts', resume_checkpoint)
        start_epoch, best_val_loss, history = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler
        )

        epoch_nums = history['epoch_nums']
        train_losses = history['train_losses']
        val_losses = history['val_losses']
        accuracies = history['accuracies']
        policy_losses = history['policy_losses']
        invalid_losses = history['invalid_losses']
        i_losses = history['i_losses']
        k_losses = history['k_losses']

        if len(val_losses) > 0:
            best_idx = val_losses.index(min(val_losses))
            no_improve_count = len(val_losses) - best_idx - 1

        resume_info = {
            'checkpoint_path': checkpoint_path,
            'start_epoch': start_epoch,
            'best_val_loss': best_val_loss
        }

    # Initialize output paths
    ckptspath = os.path.join(run_dir, 'ckpts')
    mkdir(ckptspath)
    log_dir = os.path.join(run_dir, 'log')
    mkdir(log_dir)
    writer = SummaryWriter(log_dir=log_dir)

    print_run_summary(log_print, model, train_samples, test_samples,
                      optimizer, device, resume_info)

    # Training loop
    log_print("Starting training...")
    log_print("")

    for epoch in range(start_epoch, num_epochs):
        start_time = time.time()

        # Training
        train_loss, train_policy, train_invalid, train_i, train_k = train_one_epoch_rl(
            model, train_loader, train_samples, len_train_batch,
            optimizer, device, epoch, writer,
            loss_weight_policy, loss_weight_i, loss_weight_k, loss_weight_invalid
        )

        # Validation
        val_loss, val_accuracy, val_policy, val_invalid, val_i, val_k = validate_rl(
            model, test_loader, test_samples, len_test_batch,
            device, epoch, writer,
            loss_weight_policy, loss_weight_i, loss_weight_k, loss_weight_invalid,
            use_pred_mask=use_pred_mask,
            i_threshold=i_threshold
        )

        end_time = time.time()

        # Record metrics
        epoch_nums.append(epoch + 1)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        accuracies.append(val_accuracy)
        policy_losses.append(val_policy)
        invalid_losses.append(val_invalid)
        i_losses.append(val_i)
        k_losses.append(val_k)

        log_print(
            f"[Epoch {epoch + 1:03d}/{num_epochs}] "
            f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
            f"Acc: {val_accuracy:.4f} {'(PredMask)' if use_pred_mask else '(GTMask)'} | "
            f"Policy: {val_policy:.4f} | Inv: {val_invalid:.4f} | "
            f"I: {val_i:.4f} | K: {val_k:.4f} | "
            f"Time: {end_time - start_time:.1f}s"
        )

        # Save latest model
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy,
            'use_pred_mask': use_pred_mask,
            'i_threshold': i_threshold,
            'epoch_nums': epoch_nums,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'accuracies': accuracies,
            'policy_losses': policy_losses,
            'invalid_losses': invalid_losses,
            'i_losses': i_losses,
            'k_losses': k_losses,
        }, os.path.join(ckptspath, 'latest_model.pth'))

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_accuracy': val_accuracy,
                'use_pred_mask': use_pred_mask,
                'i_threshold': i_threshold,
                'epoch_nums': epoch_nums,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'accuracies': accuracies,
                'policy_losses': policy_losses,
                'invalid_losses': invalid_losses,
                'i_losses': i_losses,
                'k_losses': k_losses,
            }, os.path.join(ckptspath, 'best_model.pth'))
            log_print("  >> Best model saved.")
            no_improve_count = 0
        else:
            no_improve_count += 1

        scheduler.step(val_loss)

        # Early stopping
        if no_improve_count >= patience:
            log_print(f"  >> Early stopping at epoch {epoch + 1}")
            break

        log_print("")

    # Plot training metrics
    log_print("Plotting metrics...")
    plot_metrics_rl(
        epoch_nums, train_losses, val_losses, accuracies,
        policy_losses, invalid_losses, i_losses, k_losses, log_dir
    )

    writer.close()
    log_print("Training completed!")
    log_print(f"Best validation loss: {best_val_loss:.4f}")
    log_print(f"Accuracy calculation mode: {'Predicted I-mask' if use_pred_mask else 'GT mask'}")
    log_print(f"Results saved to: {run_dir}")
    log_file.close()


if __name__ == "__main__":
    main()
