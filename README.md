# Image-Colorization
Three diffrent deep learning models were trained and evaluated for the colorization of grayscale images.

* Python: 3.12.4
* PyTorch: 2.9.0

## Description
For this project the CelebA dataset was used. Before training the RGB-images were converted into LAB-space due to less computational effort. The L-channel of the images represent the brightness and serves as the model-input and the AB-channels represent the colors and serve as the target for optimizing the models. Two autoencoders with a different number of layers and a classification model, called Colorize Classification Network (CCN), were trained on the data. The two autoencoders reconstructed unsatisfactory results mainly producing plain and brownish looking images. The CCN on the other hand revealed more promising results. The model successfully colorized the images showing that it learned skin- hair- lip- and eye-color and even learning to differentiate between darker and brighter skin-colors.

## References
 * The CCN was based on this [paper](https://arxiv.org/pdf/1603.08511).
 * [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)