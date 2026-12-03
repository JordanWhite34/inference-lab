import time
import torch
import numpy as np
from torch.jit import Error
from pprint import pprint
from torchvision.models import resnet50, ResNet50_Weights

def load_model(device: torch.device) -> torch.nn.Module:
    weights = ResNet50_Weights.IMAGENET1K_V2   # explicitly selects a pretrained checkpoint for reproducibility

    model = resnet50(weights=weights)         # instantiates the architecture and loads pretrained params
    model = model.to(device)
    model.eval()    # sets layers such as BatchNorm into eval mode

    return model

def synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize(device)

def benchmark(
    model: torch.nn.Module,
    img: torch.Tensor,
    warmup: int = 20,
    iterations: int = 100,
) -> dict:
    times = []

    with torch.inference_mode():
        for i in range(warmup + iterations):

            synchronize(img.device) # make sure GPU is idle before starting, pass in device is good practice, helpful when multiple GPUs
            start = time.perf_counter()

            _ = model(img)

            synchronize(img.device) # wait for GPU to finish (GPU operations are asynchronous so we need this)
            elapsed = time.perf_counter() - start
            elapsed_ms = elapsed * 1000

            if i >= warmup:
                times.append(elapsed_ms)

    if len(times) != iterations:
        raise ValueError(f"iterations amount not met, {len(times)} elements in recorded times")

    total_time = np.sum(times)

    return {
        "mean_latency_ms": np.mean(times),
        "p95_latency_ms": np.percentile(times, 95),
        "throughput_images_per_sec": 1000 * iterations / total_time,
    }






if __name__ == "__main__":
    TRACK_GRAD_TEST = False
    device = torch.device("mps")
    model = load_model(device)

    print(f"Model loaded on {device}")

    img = torch.rand(1, 3, 224, 224).to(device)
    if TRACK_GRAD_TEST:
        with torch.no_grad():   # disables autograd recording (not sure what that is)
            output = model(img)
            print(output.shape)
        with torch.inference_mode():
            output = model(img)
            print(output.shape)

    bm = benchmark(model, img)

    pprint(bm)
