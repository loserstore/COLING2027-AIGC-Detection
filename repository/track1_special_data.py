"""Full-data adapter paths for inference."""
from track1_encoder_data import ROOT,digest,write
from track1_full_data import FULL,BASES
BASE={k:FULL/k/"model" for k in BASES}
FUSION=ROOT/"fusion"
