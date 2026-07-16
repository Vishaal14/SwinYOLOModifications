# SwinYOLOModifications
This repository will contain various models trained on the Pascal VOC 2007+2012 Dataset in order to understand the whys behind no improvement of results from the base SwinYOLO model

The SwinYOLO base model will contain the code for having traine using the Swin Transformer as a backbone and YOLOv5 for the neck and head of the model.

Further modifications such as Coordinate Attention, Feature Selection, replacement of PANet Neck using BiFPN have been analysed in other model files.

All the files are runnable (no external imports required, all imports are mentioned within the file itself and will be installed during runtime) as is and it is generally preferable to run on a GPU to improve training speed.

The dataset has been provided as a .zip file within the repository itself and can be downloaded as well.
