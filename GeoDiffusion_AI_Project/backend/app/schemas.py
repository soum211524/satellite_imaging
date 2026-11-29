from pydantic import BaseModel, Field


class ProcessRequest(BaseModel):
    restoration: str = Field(default="auto", pattern="^(auto|none|denoise|deblur|dehaze|super_resolution)$")
    method: str = Field(default="diffusion", pattern="^(classical|diffusion)$")
    run_segmentation: bool = True
    run_sam2: bool = True
    sync: bool = False


class ChangeDetectionRequest(BaseModel):
    scene_a_id: str
    scene_b_id: str
    threshold: float = 0.15
