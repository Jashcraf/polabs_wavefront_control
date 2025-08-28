# This is just HCIPy's EFC demo with a Vortex Coronagraph

from hcipy import *
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
from astropy.io import fits
from datetime import datetime
from pathlib import Path

# Input parameters
pupil_diameter = 7e-3 # m
wavelength = 700e-9 # m
focal_length = 500e-3 # m
vortex_charge = 6 
write_jacobian = True
overwrite_jacobian = True
jacobian_path = None # For loading an existing Jacobian
polarization_filtering = False
# ----------------------

def circular_polarizer_in(wavefront):
    lpol_in = LinearPolarizer(0)
    qwp_in = QuarterWavePlate(np.pi / 4)
    wavefront = qwp_in(lpol_in(wavefront))
    return wavefront

def circular_polarizer_out(wavefront):
    lpol_out = LinearPolarizer(np.pi / 2)
    qwp_out = QuarterWavePlate(np.pi / 4)
    wavefront = lpol_out(qwp_out(wavefront))
    return wavefront

current_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
num_actuators_across = 32
actuator_spacing = 1.05 / 32 * pupil_diameter
aberration_ptv = 0.02 * wavelength # m

epsilon = 1e-9

spatial_resolution = focal_length * wavelength / pupil_diameter
iwa = 2 * spatial_resolution
owa = 12 * spatial_resolution
offset = 1 * spatial_resolution

efc_loop_gain = 0.5

# Create grids
pupil_grid = make_pupil_grid(512, pupil_diameter * 1.2)
focal_grid = make_focal_grid(8, 16, spatial_resolution=spatial_resolution)
prop = FraunhoferPropagator(pupil_grid, focal_grid, focal_length)

# Create aperture and dark zone
aperture = Field(np.exp(-(pupil_grid.as_('polar').r / (0.5 * pupil_diameter))**30), pupil_grid)
aperture = circular_aperture(pupil_diameter)(pupil_grid)
lyot_stop = Apodizer(circular_aperture(0.9 * pupil_diameter)(pupil_grid))

dark_zone = circular_aperture(2 * owa)(focal_grid)
dark_zone -= circular_aperture(2 * iwa)(focal_grid)
dark_zone *= focal_grid.x > offset
dark_zone = dark_zone.astype(bool)

# Create optical elements
coronagraph = VectorVortexCoronagraph(charge=vortex_charge, q=8 * 16)
# coronagraph = PerfectCoronagraph(aperture, order=6)

tip_tilt = make_zernike_basis(3, pupil_diameter, pupil_grid, starting_mode=2)
aberration = SurfaceAberration(pupil_grid, aberration_ptv, pupil_diameter, remove_modes=tip_tilt, exponent=-3)

influence_functions = make_gaussian_influence_functions(pupil_grid, num_actuators_across, actuator_spacing)
deformable_mirror = DeformableMirror(influence_functions)

def get_image(actuators=None, include_aberration=True):
    if actuators is not None:
        deformable_mirror.actuators = actuators

    wf = Wavefront(aperture, wavelength)
    if include_aberration:
        wf = aberration(wf)
    wf = deformable_mirror(wf)
    
    if polarization_filtering:
        wf = circular_polarizer_in(wf)
    
    wf = coronagraph(wf)
    
    if polarization_filtering:
        wf = circular_polarizer_in(wf)
    
    wf = lyot_stop(wf)
    img = prop(wf)

    return img

img_ref = prop(Wavefront(aperture, wavelength)).intensity

def get_jacobian_matrix(get_image, dark_zone, num_modes):
    responses = []
    amps = np.linspace(-epsilon, epsilon, 2)
    
    for i, mode in tqdm(enumerate(np.eye(num_modes))):
        response = 0

        for amp in amps:
            response += amp * get_image(mode * amp, include_aberration=False).electric_field
        
        # Will et. al says that a pair-wise estimator would see a coherent mixture of fields
        response = np.sum(response, axis=(0, 1)) / 4
        response /= np.var(amps)
        response = response[dark_zone]

        responses.append(np.concatenate((response.real, response.imag)))

    jacobian = np.array(responses).T
    return jacobian

jacobian = get_jacobian_matrix(get_image, dark_zone, len(influence_functions))

if write_jacobian:
    hdu = fits.PrimaryHDU(jacobian)
    hdu.header['charge'] = vortex_charge
    hdu.writeto(f"jacobian_charge{vortex_charge}_{current_time}", overwrite=overwrite_jacobian)

def run_efc(get_image, dark_zone, num_modes, jacobian, rcond=1e-2):
    # Calculate EFC matrix
    efc_matrix = inverse_tikhonov(jacobian, rcond)

    # Run EFC loop
    current_actuators = np.zeros(num_modes)

    actuators = []
    electric_fields = []
    images = []

    for i in tqdm(range(50)):
        img = get_image(current_actuators)

        electric_field = np.sum(img.electric_field, axis=(0, 1))
        image = img.intensity

        actuators.append(current_actuators.copy())
        electric_fields.append(electric_field)
        images.append(image)

        x = np.concatenate((electric_field[dark_zone].real, electric_field[dark_zone].imag))
        y = efc_matrix.dot(x)

        current_actuators -= efc_loop_gain * y

    return actuators, electric_fields, images

actuators, electric_fields, images = run_efc(get_image, dark_zone, len(influence_functions), jacobian)


def make_animation_1dm(actuators, electric_fields, images, dark_zone):
    anim = FFMpegWriter('video.mp4', framerate=5)

    num_iterations = len(actuators)
    average_contrast = [np.mean(image[dark_zone] / img_ref.max()) for image in images]

    electric_field_norm = mpl.colors.LogNorm(10**-5, 10**(-2.5), True)

    for i in range(num_iterations):
        plt.clf()

        plt.subplot(2, 2, 1)
        plt.title('Electric field')
        electric_field = electric_fields[i] / np.sqrt(img_ref.max())
        imshow_field(electric_field, norm=electric_field_norm, grid_units=spatial_resolution)
        contour_field(dark_zone, grid_units=spatial_resolution, levels=[0.5], colors='white')

        plt.subplot(2, 2, 2)
        plt.title('Intensity image')
        imshow_field(np.log10(images[i] / img_ref.max()), grid_units=spatial_resolution, cmap='inferno', vmin=-10, vmax=-5)
        plt.colorbar()
        contour_field(dark_zone, grid_units=spatial_resolution, levels=[0.5], colors='white')

        plt.subplot(2, 2, 3)
        deformable_mirror.actuators = actuators[i]
        plt.title('DM surface in nm')
        imshow_field(deformable_mirror.surface * 1e9, grid_units=pupil_diameter, mask=aperture, cmap='RdBu', vmin=-5, vmax=5)
        plt.colorbar()

        plt.subplot(2, 2, 4)
        plt.title('Average contrast')
        plt.plot(range(i), average_contrast[:i], 'o-')
        plt.xlim(0, num_iterations)
        plt.yscale('log')
        plt.ylim(1e-11, 1e-5)
        plt.grid(color='0.5')

        plt.suptitle('Iteration %d / %d' % (i + 1, num_iterations), fontsize='x-large')

        anim.add_frame()
    # plt.close()
    # anim.close()

    return anim

anim = make_animation_1dm(actuators, electric_fields, images, dark_zone)
anim.show()
