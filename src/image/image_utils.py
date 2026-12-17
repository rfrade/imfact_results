from typing import Tuple
import torchvision.transforms as transforms
from torchvision.io import read_image
from typing import List
import PIL
from PIL import Image
import numpy as np


def get_filename(filepath):
    """
        for a filepath like /home/user/image0.jpg returns image0.jpg
    """
    splitted = filepath.split("/")
    # get file name and separates from
    filename = splitted[(len(splitted) - 1)]
    return filename


class ImageUtils:
    """ Contain utility functions to deal with images """

    @staticmethod
    def resize_image(pil_image, size=(224, 224)):
        scaler = transforms.Resize(size)
        scaled = scaler(pil_image)
        return scaled

    @staticmethod
    def resize_image_list(image_list: List[PIL.Image],
                          destination_path: str):
        resized_images = []
        for img in image_list:
            resized = ImageUtils.resize_image(img)
            splitted = img.filename.split("/")
            filename = splitted[len(splitted) - 1]
            resized.save(f"{destination_path}/{filename}")
            resized_images.append(img)
        return resized_images

    @staticmethod
    def resize_images_in_folder(origin_folder: str,
                                destination_folder: str,
                                dimension: Tuple[float, float]):

        files = [f for f in os.listdir(origin_folder) if "jpg" in f or "png" in f]
        for f in files:
            img = read_image(f"{origin_folder}/{f}")
            resized = ImageUtils.resize_image(img)

    @staticmethod
    def random_pil_image(size: Tuple[int, int] = (500, 500)) -> PIL.Image:
        array = np.random.rand(size[0], size[1], 3) * 255
        im = PIL.Image.fromarray(array.astype('uint8')).convert('RGB')
        return im
