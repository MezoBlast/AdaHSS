import torch


def band_residuals(bands, rgb):
    """Residual of each band after least-squares regression on RGB and a constant.

    `bands` is K×H×W and `rgb` is 3×H×W, both on the content area.
    """
    pixels = rgb.flatten(1).T.double()
    x = torch.cat((pixels, pixels.new_ones(len(pixels), 1)), dim=1)
    y = bands.flatten(1).T.double()
    beta = torch.linalg.solve(x.T @ x, x.T @ y)
    return (y - x @ beta).T.reshape(bands.shape).float()
