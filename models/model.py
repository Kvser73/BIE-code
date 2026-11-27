import torch
import torch.nn as nn
import torchvision.models as models
from models.fastkan import FastKAN


# Policy network
class PolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_p=0.3):
        super(PolicyNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.featurei = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, input_dim-1),
        )

        self.featurestep = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        f = self.network(x)
        outfeature = self.featurei(f)
        outstep = self.featurestep(f)

        return outfeature,outstep


# Image-to-parameter prediction network
class ImageToParamsNetRL(nn.Module):
    def __init__(self, pretrained=True, dropout_p=0.3, num_params=15, hidden_dim=256):
        super(ImageToParamsNetRL, self).__init__()

        # ResNet18 encoder
        self.backbone = models.resnet18(pretrained=pretrained)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Policy network
        self.policy_net = PolicyNet(input_dim=num_ftrs + 1, hidden_dim=hidden_dim, output_dim=num_params, dropout_p=dropout_p)

        # Binary classification head
        self.i_head = nn.Sequential(
            nn.Linear(num_ftrs, 256),
            nn.SiLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_params),
        )

        # Parameter regression head
        self.k_head = nn.Sequential(
            nn.Linear(num_ftrs, 256),
            nn.SiLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_params),
        )

    def forward(self, x, step=None):
        # Extract image features
        features = self.backbone(x)
        batch_size = features.size(0)

        # Predict i and k
        i_pred = self.i_head(features)
        k_pred = self.k_head(features)

        # Predict sequential actions
        if step is None:
            p_logits_list = []
            for t in range(15):
                step_tensor = torch.full((batch_size, 1), t,
                                         dtype=torch.float32, device=x.device)
                policy_input = torch.cat([features, step_tensor], dim=1)
                outfeature,p_logits_t = self.policy_net(policy_input)
                features = outfeature
                p_logits_list.append(p_logits_t)

            p_logits = torch.stack(p_logits_list, dim=1)
        else:
            step_tensor = step.unsqueeze(1).float()
            policy_input = torch.cat([features, step_tensor], dim=1)
            outfeature,p_logits = self.policy_net(policy_input)

        return p_logits, i_pred, k_pred

    # Select an action
    def select_action(self, x, step, used_mask=None, deterministic=False):
        p_logits, _, _ = self.forward(x, step)

        if used_mask is not None:
            p_logits = p_logits.masked_fill(used_mask, -1e9)

        probs = torch.softmax(p_logits, dim=-1)

        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

        log_prob = torch.log(probs.gather(1, action.unsqueeze(1)) + 1e-8).squeeze(1)

        return action, log_prob


# Count model parameters
def count_parameters(model, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ImageToParamsNetRL().to(device)

    B = 8
    x = torch.randn(B, 3, 256, 256, device=device)

    # Test training mode
    print("===== Training Mode =====")
    p_logits, i_pred, k_pred = model(x)
    print(f"p_logits shape: {p_logits.shape}")
    print(f"i_pred shape: {i_pred.shape}")
    print(f"k_pred shape: {k_pred.shape}")

    # Test inference mode
    print("\n===== Inference Mode =====")
    step = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], device=device)
    p_logits_single, _, _ = model(x, step)
    print(f"Single step p_logits shape: {p_logits_single.shape}")

    # Test action selection
    print("\n===== Action Selection =====")
    action, log_prob = model.select_action(x, step)
    print(f"Selected actions: {action}")
    print(f"Log probs: {log_prob}")

    # Count parameters
    total_params = count_parameters(model, trainable_only=False)
    train_params = count_parameters(model, trainable_only=True)
    print(f'\n===== Model Params =====')
    print(f'Total params: {total_params:,}')
    print(f'Trainable params: {train_params:,}')
