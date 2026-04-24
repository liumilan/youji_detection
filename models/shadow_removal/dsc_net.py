import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List, Dict, Any


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels // 2, in_channels // 2,
                kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionBlock(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class DSCNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 64,
        bilinear: bool = True,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_attention = use_attention
        
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        
        factor = 2 if bilinear else 1
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)
        
        if use_attention:
            self.att1 = AttentionBlock(base_channels * 16 // factor, base_channels * 8, base_channels * 8)
            self.att2 = AttentionBlock(base_channels * 8 // factor, base_channels * 4, base_channels * 4)
            self.att3 = AttentionBlock(base_channels * 4 // factor, base_channels * 2, base_channels * 2)
            self.att4 = AttentionBlock(base_channels * 2 // factor, base_channels, base_channels)
        
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        
        self.outc_shadow = OutConv(base_channels, 1)
        self.outc_illumination = OutConv(base_channels, 3)
        self.outc_reflectance = OutConv(base_channels, 3)
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        if self.use_attention:
            x5_att = self.att1(x5, x5)
            x = self.up1(x5_att, x4)
            x_att = self.att2(x, x3)
            x = self.up2(x_att, x2)
            x_att = self.att3(x, x1)
            x = self.up3(x_att, x1[:, :, :x.shape[2], :x.shape[3]])
            x_att = self.att4(x, x1)
            x = self.up4(x_att, x1)
        else:
            x = self.up1(x5, x4)
            x = self.up2(x, x3)
            x = self.up3(x, x2)
            x = self.up4(x, x1)
        
        shadow_mask = torch.sigmoid(self.outc_shadow(x))
        illumination = torch.sigmoid(self.outc_illumination(x))
        reflectance = torch.sigmoid(self.outc_reflectance(x))
        
        restored = reflectance * illumination
        
        return shadow_mask, illumination, reflectance, restored


class ShadowRemovalLoss(nn.Module):
    def __init__(
        self,
        lambda_shadow: float = 1.0,
        lambda_illumination: float = 0.5,
        lambda_reflectance: float = 0.5,
        lambda_total: float = 1.0
    ):
        super().__init__()
        self.lambda_shadow = lambda_shadow
        self.lambda_illumination = lambda_illumination
        self.lambda_reflectance = lambda_reflectance
        self.lambda_total = lambda_total
        
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        self.bce_loss = nn.BCELoss()
    
    def forward(
        self,
        shadow_mask: torch.Tensor,
        illumination: torch.Tensor,
        reflectance: torch.Tensor,
        restored: torch.Tensor,
        target_shadow: torch.Tensor,
        target_image: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_shadow = self.bce_loss(shadow_mask, target_shadow)
        
        loss_illumination = self.l1_loss(illumination, target_image)
        loss_reflectance = self.l1_loss(reflectance, target_image)
        loss_restored = self.l1_loss(restored, target_image)
        
        total_loss = (
            self.lambda_shadow * loss_shadow +
            self.lambda_illumination * loss_illumination +
            self.lambda_reflectance * loss_reflectance +
            self.lambda_total * loss_restored
        )
        
        loss_dict = {
            "total": total_loss.item(),
            "shadow": loss_shadow.item(),
            "illumination": loss_illumination.item(),
            "reflectance": loss_reflectance.item(),
            "restored": loss_restored.item()
        }
        
        return total_loss, loss_dict


class ShadowRemovalProcessor:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        input_size: Tuple[int, int] = (256, 256)
    ):
        self.device = device
        self.input_size = input_size
        
        self.model = DSCNet(
            in_channels=3,
            out_channels=3,
            base_channels=64,
            use_attention=True
        ).to(device)
        
        if model_path and Path(model_path).exists():
            self._load_weights(model_path)
        
        self.model.eval()
        
        self._setup_transforms()
    
    def _load_weights(self, model_path: str):
        checkpoint = torch.load(model_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
    
    def _setup_transforms(self):
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        
        self.transform = A.Compose([
            A.Resize(height=self.input_size[0], width=self.input_size[1]),
            A.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5],
                max_pixel_value=255.0
            ),
            ToTensorV2(),
        ])
    
    def preprocess(self, image: torch.Tensor) -> torch.Tensor:
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
        
        return image.to(self.device)
    
    def postprocess(
        self,
        output: torch.Tensor,
        original_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        output = output.squeeze(0).cpu().detach().numpy()
        output = np.transpose(output, (1, 2, 0))
        
        output = (output * 255).clip(0, 255).astype(np.uint8)
        
        if original_size:
            import cv2
            output = cv2.resize(output, (original_size[1], original_size[0]))
        
        return output
    
    @torch.no_grad()
    def remove_shadow(
        self,
        image: torch.Tensor,
        return_intermediate: bool = False
    ):
        original_size = (image.shape[-2], image.shape[-1])
        
        x = self.preprocess(image)
        
        shadow_mask, illumination, reflectance, restored = self.model(x)
        
        restored_image = self.postprocess(restored, original_size)
        
        if return_intermediate:
            shadow_mask_np = self.postprocess(shadow_mask.repeat(1, 3, 1, 1), original_size)
            illumination_np = self.postprocess(illumination, original_size)
            reflectance_np = self.postprocess(reflectance, original_size)
            
            return {
                "restored": restored_image,
                "shadow_mask": shadow_mask_np,
                "illumination": illumination_np,
                "reflectance": reflectance_np
            }
        
        return restored_image
    
    @torch.no_grad()
    def process_batch(
        self,
        images: torch.Tensor
    ) -> torch.Tensor:
        x = images.to(self.device)
        
        _, _, _, restored = self.model(x)
        
        return restored
    
    def train_model(
        self,
        train_dataloader,
        val_dataloader=None,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        save_dir: str = "./checkpoints"
    ):
        from pathlib import Path
        from tqdm import tqdm
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = ShadowRemovalLoss()
        
        best_val_loss = float("inf")
        
        for epoch in range(epochs):
            self.model.train()
            train_losses = {"total": 0.0, "shadow": 0.0, "illumination": 0.0, 
                           "reflectance": 0.0, "restored": 0.0}
            
            pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in pbar:
                images = batch["images"].to(self.device)
                shadow_masks = batch["shadow_masks"].to(self.device)
                targets = batch["targets"].to(self.device)
                
                optimizer.zero_grad()
                
                shadow_mask_pred, illumination, reflectance, restored = self.model(images)
                
                loss, loss_dict = criterion(
                    shadow_mask_pred, illumination, reflectance, restored,
                    shadow_masks, targets
                )
                
                loss.backward()
                optimizer.step()
                
                for key in train_losses:
                    train_losses[key] += loss_dict[key]
                
                pbar.set_postfix({"loss": f"{loss_dict['total']:.4f}"})
            
            scheduler.step()
            
            train_samples = len(train_dataloader)
            train_avg = {k: v / train_samples for k, v in train_losses.items()}
            
            val_loss = None
            if val_dataloader:
                self.model.eval()
                val_losses = {"total": 0.0}
                
                with torch.no_grad():
                    for batch in val_dataloader:
                        images = batch["images"].to(self.device)
                        shadow_masks = batch["shadow_masks"].to(self.device)
                        targets = batch["targets"].to(self.device)
                        
                        shadow_mask_pred, illumination, reflectance, restored = self.model(images)
                        
                        loss, _ = criterion(
                            shadow_mask_pred, illumination, reflectance, restored,
                            shadow_masks, targets
                        )
                        val_losses["total"] += loss.item()
                
                val_samples = len(val_dataloader)
                val_loss = val_losses["total"] / val_samples
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_avg["total"],
                        "val_loss": val_loss,
                    }, save_path / "best_model.pth")
            
            torch.save({
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_avg["total"],
                "val_loss": val_loss,
            }, save_path / f"model_epoch_{epoch+1}.pth")
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_avg['total']:.4f} - "
                  f"Val Loss: {val_loss:.4f}" if val_loss else "")
