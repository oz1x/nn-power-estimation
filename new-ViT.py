import torch
import torch.nn as nn
import csv
import time
import matplotlib.pyplot as plt
from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetPowerUsage, nvmlShutdown

# ----------------------------
# NVML Utilities
# ----------------------------
def init_nvml():
    nvmlInit()
    return nvmlDeviceGetHandleByIndex(0)

def get_gpu_power(device_idx=0):
    handle = nvmlDeviceGetHandleByIndex(device_idx)
    return nvmlDeviceGetPowerUsage(handle)  # in milliwatts

def shutdown_nvml():
    nvmlShutdown()

# ----------------------------
# Wrapper to repeat a layer and measure energy
# ----------------------------
class RepeatLayer(nn.Module):
    def __init__(self, layer, repeats=1000, layer_name="", energy_log=None, device_idx=0):
        super().__init__()
        self.layer = layer
        self.repeats = repeats
        self.layer_name = layer_name
        self.energy_log = energy_log
        self.device_idx = device_idx

    def forward(self, x):
        total_energy = 0.0
        total_time = 0.0
        
        for i in range(self.repeats):
            start_time = time.time()
            x = self.layer(x)
            end_time = time.time()
            
            power_watts = get_gpu_power(self.device_idx) / 1000.0  # mW -> W
            elapsed_time = end_time - start_time
            energy_joules = power_watts * elapsed_time
            
            total_energy += energy_joules
            total_time += elapsed_time
        
        # Log the aggregated result for this layer
        if self.energy_log is not None:
            avg_power = total_energy / total_time if total_time > 0 else 0.0
            self.energy_log.append({
                "layer": f"{self.layer_name}",
                "time_s": total_time,
                "power_W": avg_power,
                "energy_J": total_energy
            })
            
        return x

# ----------------------------
# Recursive wrapping utility
# ----------------------------
def repeat_transformer_blocks(module, repeats=1000, block_keywords=("Block", "Layer"), energy_log=None):
    """
    Recursively wraps modules whose class name contains any of block_keywords
    with RepeatLayer, passing in the energy_log.
    """
    for name, child in module.named_children():
        if any(keyword in type(child).__name__ for keyword in block_keywords):
            setattr(module, name, RepeatLayer(child, repeats, layer_name=name, energy_log=energy_log))
        else:
            repeat_transformer_blocks(child, repeats, block_keywords, energy_log)

# ----------------------------
# CSV Logging
# ----------------------------
def save_energy_log(energy_log, filename="energy_log.csv"):
    keys = ["layer", "time_s", "power_W", "energy_J"]
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(energy_log)

# ----------------------------
# Visualization
# ----------------------------
def plot_energy_log(energy_log, filename="energy_plot.png"):
    layers = [entry["layer"] for entry in energy_log]
    energies = [entry["energy_J"] for entry in energy_log]

    plt.figure(figsize=(12,6))
    plt.bar(layers, energies)
    plt.xticks(rotation=90)
    plt.xlabel("Layer")
    plt.ylabel("Total Energy (Joules)")
    plt.title("Total GPU Energy Consumption per Layer (All Repeats)")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# ----------------------------
# Example Usage
# ----------------------------
if __name__ == "__main__":
    from torchvision.models import vit_b_16

    # Initialize NVML
    init_nvml()

    # Prepare model
    model = vit_b_16(pretrained=False)
    model.eval()

    # Energy log list
    energy_log = []

    # Wrap transformer blocks with repeats
    repeat_transformer_blocks(model, repeats=1000, block_keywords=("Block",), energy_log=energy_log)

    # Dummy input
    x = torch.randn(1, 3, 224, 224)

    # Forward pass
    with torch.no_grad():
        _ = model(x)

    # Save CSV
    save_energy_log(energy_log)

    # Create plot
    plot_energy_log(energy_log)

    print("Energy profiling complete. CSV and plot saved.")

    # Shutdown NVML
    shutdown_nvml()
