import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn

def precompute_features(
    model,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 2,
) -> torch.utils.data.Dataset:
    """
    Create a new dataset with the features precomputed by the model backbone.

    Assumes `model` is a torchvision ResNet-like model.
    Features are taken right before the final classifier (fc).
    """
    model = model.to(device)
    model.eval()

    # Build a feature extractor: ResNet without the final FC
    # Works for torchvision.models.resnet*
    if hasattr(model, "fc"):
        feature_extractor = nn.Sequential(*list(model.children())[:-1])  # up to avgpool
    else:
        raise ValueError("Expected a ResNet-like model with attribute `fc`.")

    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    feats_list = []
    labels_list = []

    with torch.no_grad():
        for batch in loader:
            # batch can be (x,y) or (x,y,...) depending on dataset
            x = batch[0].to(device, non_blocking=True)
            y = batch[1]

            feats = feature_extractor(x)          # [B, C, 1, 1]
            feats = feats.flatten(1).cpu()        # [B, C]
            feats_list.append(feats)

            # keep labels on CPU
            if torch.is_tensor(y):
                labels_list.append(y.cpu())
            else:
                labels_list.append(torch.tensor(y))

    X = torch.cat(feats_list, dim=0)
    Y = torch.cat(labels_list, dim=0)

    return TensorDataset(X, Y)