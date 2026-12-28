"""Run once on the login node: saves the ImageNet ResNet-34 encoder, adapted to five bands."""
import torch, segmentation_models_pytorch as smp
m = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=5, classes=3)
torch.save(m.encoder.state_dict(), "/home/g700901/ananth/weed/code/resnet34_imagenet_5band.pt")
print("Saved ImageNet weights. First layer:", tuple(m.encoder.conv1.weight.shape))
