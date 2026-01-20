import numpy as np
import cv2
from scipy.fftpack import dct, idct

def rgb2ycbcr_bt601(image):
    image = np.clip(image, 0.0, 1.0)
    bt601_matrix = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], dtype=np.float32)
    bt601_offset = np.array([0.0, 0.5, 0.5], dtype=np.float32)
    ycbcr = image @ bt601_matrix.T + bt601_offset
    return np.clip(ycbcr, 0.0, 1.0)


def ycbcr2rgb_bt601(image):
    image = np.clip(image, 0.0, 1.0)
    image[:, :, 1] -= 0.5
    image[:, :, 2] -= 0.5
    matrix = np.array([[1.0, 0.0, 1.402], [1.0, -0.344136, -0.714136], [1.0, 1.772, 0.0]], dtype=np.float32)
    rgb_image = image @ matrix.T
    return np.clip(rgb_image, 0.0, 1.0)

LUMA_QT = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
])

CHROMA_QT = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]
])

def get_scaled_q_table(quality, table):
    s = (5000 / quality) if quality < 50 else (200 - 2 * quality)
    table = np.floor((table * s + 50) / 100)
    table[table == 0] = 1
    return table

def process_plane(plane, q_table):
    """Processes a single 2D plane (Y, Cb, or Cr)."""
    # Encode
    h, w = plane.shape
    blocks = plane.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    blocks = blocks * 256.0
    dct_blocks = dct(dct(blocks, axis=3, norm='ortho'), axis=2, norm='ortho')
    quantised = np.round(dct_blocks / q_table)

    # Decode
    dequantised = quantised * q_table
    idct_blocks = idct(idct(dequantised, axis=3, norm='ortho'), axis=2, norm='ortho')
    reconstructed = idct_blocks / 256.0
    return reconstructed.transpose(0, 2, 1, 3).reshape(h, w)

def process_image(y_plane, cb_plane, cr_plane, quality=50):
    """
    Expects y_plane, cb_plane, cr_plane as separate 2D numpy arrays.
    Cb and Cr may be smaller than Y.
    """
    # Generate scaled tables
    q_y = get_scaled_q_table(quality, LUMA_QT)
    q_c = get_scaled_q_table(quality, CHROMA_QT)

    # Process planes
    y_out = process_plane(y_plane, q_y)
    cb_out = process_plane(cb_plane, q_c)
    cr_out = process_plane(cr_plane, q_c)

    return y_out, cb_out, cr_out

# Read image
test_img = cv2.imread("test.png", cv2.IMREAD_COLOR_RGB).astype(np.float32) / 255.0
test_img = rgb2ycbcr_bt601(test_img)

# Test at quality 90
quality = 90
y, cb, cr = np.unstack(test_img, axis=-1)
y, cb, cr = process_image(y, cb, cr, quality=quality)
output = np.stack((y, cb, cr), axis=-1)

# Write output
output = ycbcr2rgb_bt601(output)
output = np.around(output * 255.0).astype(np.uint8)
output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
cv2.imwrite(f"{quality}.png", output)
