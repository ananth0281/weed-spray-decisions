import os, time, torch, segmentation_models_pytorch as smp
from torch.utils.flop_counter import FlopCounterMode
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
print("threads:", torch.get_num_threads())
for bands in (5, 4):
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=bands, classes=3).eval()
    params = sum(p.numel() for p in m.parameters())
    with FlopCounterMode(display=False) as fc:
        m(torch.randn(1, bands, 224, 224))
    tile = torch.randn(1, bands, 384, 480)
    with torch.no_grad():
        for _ in range(5): m(tile)
        t = time.time()
        for _ in range(30): m(tile)
    ms = (time.time() - t) / 30 * 1000
    print(f"{bands} bands: params {params/1e6:.2f} M, GMACs at 224x224 {fc.get_total_flops()/2e9:.2f}, GFLOPs at 224x224 {fc.get_total_flops()/1e9:.2f}, CPU time per 384x480 tile {ms:.1f} ms")
