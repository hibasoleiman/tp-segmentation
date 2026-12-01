# USAGE
# python predict.py

# import the necessary packages
from model import config
import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
import os

from PyQt5.QtCore import QLibraryInfo
# from PySide2.QtCore import QLibraryInfo


def get_img_name(imagePath):
        #print(imagePath)
        imagePathR = "".join(reversed(imagePath))
        pos=imagePathR.find('/')
        #print(imagePath[len(imagePath)-pos:len(imagePath)-4])
        return imagePath[len(imagePath)-pos:len(imagePath)-4]

def prepare_plot(origImage, reconImage, imagePath):
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))

    axs[0].imshow(origImage)
    axs[1].imshow(reconImage)

    axs[0].set_title("Original Image")
    axs[1].set_title("Reconstructed Image")

    fig.tight_layout()
    plotPath = config.PLOT_PATH.replace(
        get_img_name(config.PLOT_PATH),
        'predict_plot_' + get_img_name(imagePath)
    )
    fig.savefig(plotPath)
    fig.show()


def make_predictions(model, imagePath):
    model.eval()

    with torch.no_grad():
        # load and normalize the image to [0, 1]
        image = cv2.imread(imagePath)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype("float32") / 255.0

        # resize and keep a copy for plotting
        image = cv2.resize(image, (config.INPUT_IMAGE_WIDTH, config.INPUT_IMAGE_HEIGHT))
        orig = image.copy()

        # (H, W, C) -> (1, C, H, W)
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, 0)
        image = torch.from_numpy(image).to(config.DEVICE)

        # reconstruct and convert (C, H, W) -> (H, W, C)
        recon = model(image).squeeze(0)
        recon = recon.permute(1, 2, 0).cpu().numpy()
        recon = np.clip(recon, 0, 1)

        prepare_plot(orig, recon, imagePath)

if __name__ == '__main__':
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
                
        # load the image paths in our testing file and randomly select 10
        # image paths
        print("[INFO] loading up test image paths...")
        imagePaths = open(config.TEST_PATH).read().strip().split("\n")
        imagePaths = np.random.choice(imagePaths, size=10)
        
        # load our model from disk and flash it to the current device
        print("[INFO] load up model...")
        unet = torch.load(config.BEST_MODEL_PATH, weights_only=False).to(config.DEVICE)

        # iterate over the randomly selected test image paths
        for path in imagePaths:
	        # make predictions and visualize the results
	        make_predictions(unet, path)
