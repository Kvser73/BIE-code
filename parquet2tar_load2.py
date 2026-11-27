import os
import glob
import math
import tarfile
import torch
import webdataset as wds
from torch.utils.data import DataLoader
from torchvision import transforms


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# Normalize sample keys
def normalize_keys(sample: dict):
    if not isinstance(sample, dict):
        return sample
    if "jpg" not in sample:
        for k in list(sample.keys()):
            if k.endswith(".jpg"):
                sample["jpg"] = sample[k]
                break
    if "json" not in sample:
        for k in list(sample.keys()):
            if k.endswith(".json"):
                sample["json"] = sample[k]
                break
    return sample


# Filter valid samples
def has_jpg_and_json(sample: dict) -> bool:
    return isinstance(sample, dict) and ("jpg" in sample) and ("json" in sample)


# Extract image and JSON data
def pick_img_json(sample: dict):
    return {"image": sample["jpg"], "json": sample["json"]}


# Convert samples to tensors
def format_sample(sample: dict):
    img = sample["image"]
    js  = sample["json"]
    img = transform(img)
    is_e = torch.tensor(js["is_e"], dtype=torch.float32)
    p    = torch.tensor(js["p"],   dtype=torch.float32)
    k    = torch.tensor(js["k"],   dtype=torch.float32)
    img_path = js['img_path']

    return (img, is_e, p, k,img_path)


# Count valid image-JSON pairs
def count_total_samples_by_pairs(shard_list):
    total = 0
    for tar_path in shard_list:
        try:
            with tarfile.open(tar_path, "r") as tar:
                jpg_keys = set()
                json_keys = set()
                for m in tar:
                    if not m.isfile():
                        continue
                    name = m.name
                    if name.endswith(".jpg"):
                        jpg_keys.add(name[:-4])
                    elif name.endswith(".json"):
                        json_keys.add(name[:-5])
                total += len(jpg_keys & json_keys)
        except Exception:
            continue
    return total


# Build WebDataset data loader
def build_all_wds_loader(root_dir: str,
                         batch_size: int = 32,
                         num_workers: int = 0,
                         shuffle_shards=100,
                         shuffle_samples: int = 2000,
                         drop_last: bool = True):

    shard_list = sorted(glob.glob(os.path.join(root_dir, "*.tar")))
    if not shard_list:
        raise FileNotFoundError(f"No .tar shards found in: {root_dir}")

    total_samples = count_total_samples_by_pairs(shard_list)

    ds = wds.WebDataset(
        shard_list,
        shardshuffle=shuffle_shards,
        handler=wds.handlers.warn_and_continue
    )

    if shuffle_samples and shuffle_samples > 0:
        ds = ds.shuffle(shuffle_samples, initial=shuffle_samples)

    ds = (
        ds.decode("pil")
          .map(normalize_keys, handler=wds.handlers.warn_and_continue)
          .select(has_jpg_and_json)
          .map(pick_img_json, handler=wds.handlers.warn_and_continue)
          .map(format_sample, handler=wds.handlers.warn_and_continue)
    )

    pin = torch.cuda.is_available()
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=drop_last,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return loader, total_samples


if __name__ == "__main__":
    dataset_dir = "./datasets/test_Fourth"
    batch_size = 1
    loader, total_samples = build_all_wds_loader(
        dataset_dir,
        batch_size=batch_size,
        num_workers=0,
        shuffle_shards=100,
        shuffle_samples=2000
    )

    total_batches = math.ceil(total_samples / batch_size) if total_samples else 0
    print(f"Total samples (jpg+json pairs): {total_samples}")
    print(f"Batch size: {batch_size}, Estimated total batches: {total_batches}")

    for i, (img, is_e, p, k,img_path) in enumerate(loader, start=1):
        print(f"{i}/{total_batches}  img={img.shape}  is_e={is_e.shape}  p={p.shape}  k={k.shape}")
        print(img[0][0][0])
        print(img_path)
        print('i:',is_e)
        print('k:',k)
        print('p:',p)
