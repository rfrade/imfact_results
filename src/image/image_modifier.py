from PIL import Image, ImageDraw, ImageFont, ImageOps
import random
import string
import numpy as np
import os
import cv2
from image.modification_id import ModificationID
from typing import List


# TODO: decide which methods belong to the class and which don't
def get_modified_copy(image_path: str,
                      modification_list: List[ModificationID],
                      post_text="text for test",
                      resources_path=None):
    """
        return
    """
    random_color = get_random_color()
    modifier = ImageModifier(image_path, resources_path=resources_path)
    if ModificationID.BLUR in modification_list:
        modifier = modifier.blur()
    if ModificationID.CROP in modification_list:
        modifier = modifier.random_crop()
    if ModificationID.LABEL in modification_list:
        modifier = modifier.add_label_fake()
    if ModificationID.OPACITY in modification_list:
        modifier = modifier.add_opacity_to_image()
    if ModificationID.INSTAGRAM_POST in modification_list:
        modifier = modifier.to_instagram(image_text=post_text)

    return modifier.result()


def random_resize(pil_image, lower_probability_bound=0.7):
    """
        generates an image with lower
        @param lower_probability_bound: minimum resize possible
    """
    random_width = pil_image.width * np.random.uniform(0.7, 1)
    pil_image.thumbnail((random_width, pil_image.height), Image.Resampling.LANCZOS)
    return pil_image


def random_false_text():
    """ returned FALSE in several languages """
    text_false = ["FAKE", "FALSO", "BULO", "FAUX", "FALSCH", "FALSK",
                  "HAMIS", "FALSZYWY", "ложь", "Yanlış"]
    #return random.choice(text_false)
    return "FAKE"


def get_random_color():
    return tuple([round(np.random.rand() * 255) for i in range(3)])


def get_random_user_name():
    digits = "".join([random.choice(string.digits) for i in range(2)])
    chars = "".join([random.choice(string.ascii_letters) for i in range(7)])
    return (chars + digits).lower()


def get_random_number():
    return round(np.random.rand() * 1000)


class ImageModifier:
    """
        Class to create modifications to images. It has functions to crop, blur, add instagram template,
    """

    def __init__(self,
                 image_path=None,
                 pil_image=None,
                 font_border_color=None,
                 background_opacity_color=None,
                 resources_path=None):

        if not resources_path:
            resources_path = "./resources"

        if (pil_image is not None) and (image_path is not None):
            raise ValueError("PIL image and path were passed. Passe only one of the two")

        if image_path is not None:
            self.pil_image = Image.open(image_path)
        if pil_image is not None:
            self.pil_image = pil_image

        self.ICONS_PATH = f"{resources_path}/template_images/"
        self.prof_pic_folder = f"{resources_path}/profile_pictures/"
        self.ROBOTO_PATH = f"{resources_path}/Roboto"
        self.ttf_file_path = f'{self.ROBOTO_PATH}/Roboto-Regular.ttf'
        self.LEADSTORIES_PATH = "/home/rafaelmartins/phd/desenv/data/images/leadstories_img"

        self.width = 360

        self.GREY = (240, 240, 240)
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)

        if font_border_color is None:
            self.font_border_color = (185, 48, 85)
        else:
            self.font_border_color = font_border_color

        if background_opacity_color is None:
            self.background_opacity_color = (93, 198, 159)
        else:
            self.background_opacity_color = background_opacity_color

    def random_crop(self, lower_bound=0.2, higher_bound=0.8):
        """
            Crops a random area around the center of the image.
            The final image has a range of area between 0.36 to 1
            of the original image, with a mean of 0.64
        """
        width, length = self.pil_image.size

        w_start = np.random.uniform(0, lower_bound) * width
        h_start = np.random.uniform(0, lower_bound) * length
        w_end = np.random.uniform(higher_bound, 1) * width
        h_end = np.random.uniform(higher_bound, 1) * length

        self.pil_image = self.pil_image.crop((w_start, h_start, w_end, h_end))
        return self

    def blur(self, kernel_size=6):
        """ apply blur. Higher kernel generates higher blur """
        opencvImage = cv2.cvtColor(np.array(self.pil_image),
                                   cv2.COLOR_RGB2BGR)

        image = cv2.cvtColor(opencvImage, cv2.COLOR_BGR2RGB)
        blurred_image = cv2.blur(image, (kernel_size, kernel_size))

        self.pil_image = Image.fromarray(blurred_image)
        return self

    def add_text_to_image(self, image, text, font):
        W, H = image.size
        draw = ImageDraw.Draw(image)
        _, _, w, h = draw.textbbox((0, 0), text, font=font)
        draw.text(((W - w) / 2, (H - h) / 2), text, fill=self.font_border_color, font=font)  #font=font
        return image

    def generate_label_image(self, border=False, w_label=250, h_label=100):
        """
            generate a label in format of a rectangle with a text False in a random language
            @param
                border: boolean
                    indicates if a border should be added or not
        """
        img = Image.new(mode="RGBA", size=(w_label, h_label), color=self.background_opacity_color)
        if border:
            img = ImageOps.expand(img, border=7, fill=self.font_border_color)
        img = self.add_text_to_image(img, text=random_false_text(),
                                     font=self.load_roboto_font(30))
        return img #random_resize(img)

    #def round_label(radius = 50, border=False):
    #    """
    #        generate a label in format of a circle with a text False in a random language.
    #        Example of a call: round_label(border=True)
    #        @param
    #            border: boolean
    #                indicates if a border should be added or not
    #    """
    #    r = radius
    #    image = Image.new(mode="RGBA", size=(2*r+13, 2*r+13), color=(0, 0, 0, 0))
    #    draw = ImageDraw.Draw(image)
    #    if border:
    #        draw.ellipse((0, 0, 2*r+4, 2*r+4), fill=font_border_color)
    #    draw.ellipse((4, 4, 2*r, 2*r), fill=background_opacity_color)
    #
    #    label_font = ImageFont.truetype(ttf_file_path, 30)
    #    image = self.add_text_to_image(image, ImageModifier.random_false_text(),
    #                              font=self.load_roboto_font(30))
    #    return ImageModifier.random_resize(image)

    def add_opacity_to_image(self, opacity_level=130):
        alpha = Image.new(mode="RGBA", size=self.pil_image.size, color=self.background_opacity_color)
        alpha.putalpha(opacity_level)
        self.pil_image.paste(alpha, (0, 0), mask=alpha)
        return self

    def add_label_fake(self, border=True):
        """
            add a label with the work FAKE written to the given image
        """
        w_image, h_image = self.pil_image.size
        w_label = int(w_image*0.3)
        h_label = int(h_image*0.3)
        label = self.generate_label_image(border, w_label, h_label)

        rand = np.random.rand()
        w_random = round((w_image - w_label) * rand)

        rand = np.random.rand()
        h_random = round((h_image - h_label) * rand)

        #.rotate(-10, resample=Image.BICUBIC, expand=True)
        #label = get_masked_image(label)
        self.pil_image.paste(label, (w_random, h_random))
        return self

    def load_roboto_font(self, font_size):
        return ImageFont.truetype(
            f'{self.ROBOTO_PATH}/Roboto-Regular.ttf', font_size
        )

    def get_random_profile_pic(self):
        """
            return PIL.Image
        """
        profile_pics = [f for f in os.listdir(self.prof_pic_folder) if "png" in f]
        image_name = random.choice(profile_pics)
        return Image.open(f"{self.prof_pic_folder}/{image_name}")

    def get_icons_line(self, width=360, background_color=(255, 255, 255)):
        """
            returns an image with the icons 'like', 'comment', 'share'
        """
        icon_resize = (25, 25)
        distance = 55
        y_coord = 7

        icons_line = Image.new(mode="RGBA", size=(width, 40), color=background_color)
        heart = Image.open(f"{self.ICONS_PATH}/heart.png").resize(icon_resize)
        comment = Image.open(f"{self.ICONS_PATH}/comment.png").resize(icon_resize)
        share = (Image.open(f"{self.ICONS_PATH}/instagram-share-icon.png")
                 .convert("RGBA").resize(icon_resize))
        bookmark_icon = (Image.open(f"{self.ICONS_PATH}/bookmark.png").resize(icon_resize))

        icons_line.paste(heart, (4, y_coord), mask=heart)
        icons_line.paste(comment, (4 + distance, y_coord), mask=comment)
        icons_line.paste(share, (4 + 2 * distance, y_coord), mask=share)

        icons_line.paste(bookmark_icon, (width - 40, y_coord), mask=bookmark_icon)

        return icons_line

    def get_likes_line(self, width, user_text, background_color=(255, 255, 255)):
        icon_resize = (18, 18)
        distance = 55
        y_coord = 7

        icons_line = Image.new(mode="RGBA", size=(width, 50), color=background_color)

        text_likes = f"Liked  by  {get_random_user_name()}  and  {get_random_number()}  others"
        text_comment = f"{get_random_user_name()}  {user_text}"

        profile_pic = self.get_random_profile_pic()
        profile_pic = profile_pic.resize(icon_resize)
        icons_line.paste(profile_pic, (10, 10), mask=profile_pic)

        draw = ImageDraw.Draw(icons_line)
        draw.text((38, 12), text_likes, fill=(0, 0, 0), font=self.load_roboto_font(12))
        draw.text((10, 32), text_comment, fill=(0, 0, 0), font=self.load_roboto_font(12))

        return icons_line

    def to_instagram(self, image_text):
        """ puts the image inside an instagram template"""
        WHITE = (255, 255, 255)
        width = 360
        main_image = self.pil_image
        main_image_width, main_image_length = main_image.size

        im = Image.new(mode="RGBA", size=(width, main_image_length + 120),
                       color=WHITE)  #, color=white

        profile_pic = self.get_random_profile_pic()
        user_name = get_random_user_name()
        user_name_font = ImageFont.truetype(self.ttf_file_path, 12)

        im.paste(profile_pic, (10, 10), mask=profile_pic)

        draw = ImageDraw.Draw(im)
        draw.text((42, 15), user_name, fill=(0, 0, 0), font=user_name_font)

        x_coord = 0
        if main_image.width < width:
            x_coord = round((width - main_image.width) / 2)

        y_coord = 40
        #additional_y = 0
        #if (main_image.height < 280):
        #    additional_y = 30

        im.paste(main_image, (x_coord, y_coord))
        im.paste(self.get_icons_line(background_color=WHITE), (0, main_image_length))
        im.paste(self.get_likes_line(width, user_text=image_text,
                                     background_color=WHITE), (0, main_image_length + 35))

        self.pil_image = im
        return self

    def result(self):
        return self.pil_image
