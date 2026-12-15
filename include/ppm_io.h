/* ppm_io.h - PPM still-image file I/O (host boundary, see ppm_io.c). */
#ifndef PPM_IO_H
#define PPM_IO_H

#include "det_limits.h"
#include "image.h"

/* Read a binary PPM (P6 = RGB, P5 = grey, expanded to RGB) into img.
 * img must already be bound with image_init(); its width/height fields are
 * the maximum the buffer accepts. On success width/height describe the file.
 * maxval must be 255; 16-bit PPM is rejected (DET_ERR_FORMAT). */
DetStatus image_read_ppm(const char *path, Image *img);

/* Write img as binary P6 PPM. */
DetStatus image_write_ppm(const char *path, const Image *img);

#endif /* PPM_IO_H */
