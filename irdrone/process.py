# -*- coding: utf-8 -*-
"""
image processing utilities
"""
import cv2
import sys
import matplotlib.pyplot as plt
import numpy as np
import os
import os.path as osp
import PIL.Image
import PIL.ExifTags
import exifread
import datetime
from pathlib import Path
import logging
from os import mkdir
sys.path.append(osp.join(osp.dirname(__file__), ".."))
from irdrone.utils import Style, conversionGPSdms2dd, get_polar_shading_map, contrast_stretching, contrast_stretching_8bit  # noqa: F401
from irdrone.file_utils import has_suffix, with_suffix_ci
import config as cf
import image_io
import subprocess
import json
from contextlib import contextmanager


# External tool paths: one lookup for the whole project, see config.py.
RAWTHERAPEEPATH = cf.RAWTHERAPEEPATH
EXIFTOOLPATH = cf.EXIFTOOLPATH

shading_correction_DJI = None
shading_correction_DJI_linear = None   # the same map as a gain in linear light (config.LINEAR_BANDS)
shading_correction_M20 = None
SJCAM_M20_PROFILE_CONTROL_POINTS = {
    "R" :[(-2013.186139572626, 1.0285597058816314), (196.1657528923779, 1.0138095996814964), (672.4623430384404, 0.9758875264857452), (1240.4111479507396, 1.0150339670490343), (1686.281583682889, 1.068122341155305), (2056.884896435969, 1.204810909017386), (2396.436069270902, 1.2303145442390813), (3045.416916737508, 0.7854837645467905), (3357.444414697938, 0.3475093200941026)],
    "G": [(-1818.1593058299723, 0.9593926491976511), (184.6507089333645, 1.016621860616801), (672.4623430384404, 0.9758875264857452), (1240.4111479507396, 1.0150339670490343), (1672.6256359791887, 1.0733830394880173), (2022.0053655849624, 1.2150426799356917), (2363.4446467906046, 1.245596720032249), (2994.7102946010355, 0.7414550584390546), (3256.7450918053655, 0.32619787712675397)],
    "B":[(-1872.1109909763832, 0.9448023256039491), (174.521941381101, 1.016191567620653), (650.7576814104391, 0.9787972027547605), (1241.1325657443285, 1.0204409272645043), (1668.6554117791238, 1.0786695019553694), (2008.6199153783855, 1.2239852542049876), (2347.1015157298157, 1.2613796190708801), (2895.4546895993954, 0.7369495461155825), (3357.444414697938, 0.3475093200941026)]
}


def load_tif(in_file):
    flags = cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR
    flags |= cv2.IMREAD_IGNORE_ORIENTATION
    # RawTherapee TIFFs carry DNG-specific tags unknown to libtiff, which makes
    # OpenCV print harmless "TIFF_Warning ... Unknown field" lines: mute them here.
    cv_logging = getattr(getattr(cv2, "utils", None), "logging", None)
    previous_level = cv_logging.getLogLevel() if cv_logging else None
    if cv_logging:
        cv_logging.setLogLevel(cv_logging.LOG_LEVEL_ERROR)
    try:
        image = image_io.imread(in_file, flags=flags)
    finally:
        if cv_logging:
            cv_logging.setLogLevel(previous_level)
    if image is None:
        raise OSError(f"Could not read TIFF image: {in_file}")
    # float32: half the memory of float64 and faster, far more precise than the 16 bits read
    return np.divide(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), np.float32(2.**16-1), dtype=np.float32)

def cached_tif(path):
    return path[:-4]+"_RawTherapee.tif"

# Threads RawTherapee may use for one conversion; None: the physical cores.
# The alignment workers lower it to their share of the cores.
rawtherapee_threads = None


def rawtherapee_environment():
    """Environment of a RawTherapee conversion (see config.rawtherapee_environment)."""
    return cf.rawtherapee_environment(rawtherapee_threads)


def load_dng(path, template="DJI_neutral.pp3"):
    out_file = cached_tif(path)
    if osp.isfile(out_file):
        try:
            return load_tif(out_file), out_file
        except (OSError, cv2.error):
            logging.warning("Discarding unreadable RawTherapee proxy: %s", out_file)
            os.remove(out_file)
    cmd = [
        cf.require_tool("RAWTHERAPEEPATH"),
        "-t", "-o", out_file,
        "-p", osp.join(osp.dirname(__file__), "..", "thirdparty", "rawtherapee", template),
        "-c", path
    ]

    completed = subprocess.run(cmd, check=False, env=rawtherapee_environment())
    if completed.returncode != 0:
        raise RuntimeError(
            f"RawTherapee failed to convert {path} (exit code {completed.returncode})."
        )
    if not osp.isfile(out_file):
        raise RuntimeError(f"RawTherapee did not create the expected TIFF: {out_file}")
    return load_tif(out_file), out_file


def get_gimbal_info(pth: Path):
    exif_file = pth.with_suffix(".exif")
    if exif_file.exists():
        with open(exif_file, "r") as fi:
            dic = json.load(fi)
    else:
        cmd = [EXIFTOOLPATH, pth]
        p = subprocess.run(cmd,  capture_output=True, text=True)
        output_text = p.stdout
        lines = output_text.split("\n")
        dic = dict()
        for li in lines:
            # "Gimbal Yaw Degree : +70.20". Recent ExifTool versions also print
            # "Gimbal Degree : 702,-899,0" (all three angles in 1/10 degree): skip it.
            name, sep, value = li.partition(":")
            if not sep or not name.strip().endswith(" Degree"):
                continue
            try:
                dic[name.split(" Degree")[0].strip()] = float(value)
            except ValueError:
                continue
        with open(exif_file, "w") as fi:
            json.dump(dic, fi)
    return dic

def infoCameraIRdrone():
    try:
        odm_camera_conf = Path(__file__).parent / ".." / "thirdparty" / "odm_data" / "irdrone_multispectral.json"
        file = open(odm_camera_conf, 'r')
        dicCameraIRdrone = json.load(file)
        for inpkey in dicCameraIRdrone.keys():
            list = inpkey.split()
            cameraMaker = list[0]
            cameraModel = list[1]
            widthCapteur = int(list[2])
    except:
        cameraMaker = cf.IRD_CAMERA_MAKER
        cameraModel = cf.IRD_CAMERA_MODEL
        widthCapteur = cf.IRD_PIX_X
    try:
        odm_camera_calibration = Path(__file__).parent / ".." / "calibration" / "DJI_RAW" / "calibration.json"
        file = open(odm_camera_calibration, 'r')
        dicCameraIRdroneCalibration = json.load(file)
        focalPix = round((dicCameraIRdroneCalibration['mtx'][0][0] + dicCameraIRdroneCalibration['mtx'][1][1]) / 2, 1)
        focalLength = 1000 * focalPix * cf.IRD_LPIX   # focal in mm
        focalLengthIN35mmFormat = float(focalPix / widthCapteur) * 36.
        lensInfo = '%s mm f/%s' % (str(round(focalLengthIN35mmFormat, 0)),  str(round(cf.VIS_CAMERA_F_MAX,1)))
    except:
        focalLength = cf.IRD_FOCAL_LENGTH
        focalLengthIN35mmFormat = cf.IRD_FOCAL_LENGTH_35MM
        lensInfo = cf.IRD_LENS_INFO
    return cameraMaker, cameraModel, focalLength, focalLengthIN35mmFormat, lensInfo



def copy_metadata(pth_src, pth_dst):
    cameraMaker, cameraModel, focalLength, focalLengthIN35mmFormat, lensInfo = infoCameraIRdrone()
    #
    #  Copying Exif data from a pth_src image  (HYPRLAPSE_XXXX.DNG) in pth_dst (img_XXXX_Y.tif or .jpg)
    #  + modification or addition of Tags in the pth_dst image and write (cmd  "-overwrite_original", "-fast")

    cmd = [EXIFTOOLPATH, "-TagsFromFile", pth_src,
           f"-Make={cameraMaker}",
           f'-Model={cameraModel}',
           f'-UniqueCameraModel={cf.IRD_CAMERA_DESCRIPTION}',
           f'-SerialNumber={cf.IRD_CAMERA_SERIAL_NUMBER}',
           f'-CameraSerialNumber={cf.IRD_CAMERA_SERIAL_NUMBER}',
           f'-FocalLength={focalLength}',
           f'-FocalLengthIN35mmFormat={focalLengthIN35mmFormat}',
           f'-LensInfo={lensInfo}',
           f'-LensModel={cf.NIR_FILTER_MODEL}',
           f'-Copyright={cf.COPYRIGHT}',
           f'-Artist={cf.ARTIST}',
           pth_dst, "-overwrite_original",  "-fast"]

    _run_exiftool(cmd, destination=pth_dst)

    return


# ExifTool commands waiting for the end of a metadata_batch(), None outside.
_exiftool_batch = None


def _run_exiftool(cmd, destination=None):
    """Run an ExifTool command ([EXIFTOOLPATH, arguments...]), or keep it for
    the end of the current metadata_batch().

    ``destination``: the image the command writes, one of its arguments. In a
    batch, a command that only differs from an earlier one by its destination
    is merged with it (ExifTool accepts several images: the same metadata is
    read once from the source and written to each)."""
    if _exiftool_batch is None:
        subprocess.run(cmd)
        return
    cmd = list(cmd)
    if destination is not None and cmd.count(destination) == 1:
        at = cmd.index(destination)
        for earlier in _exiftool_batch:
            if isinstance(earlier, _SharedCommand) and earlier.at == at \
                    and earlier[:at] == cmd[:at] and earlier[at + len(earlier.destinations):] == cmd[at + 1:]:
                earlier.insert(at + len(earlier.destinations), destination)
                earlier.destinations.append(destination)
                return
        cmd = _SharedCommand(cmd)
        cmd.at, cmd.destinations = at, [destination]
    _exiftool_batch.append(cmd)


class _SharedCommand(list):
    """ExifTool command of a batch that may get other destination images
    (``at``: index of the first one, ``destinations``: all of them)."""


def _exiftool_batch_command(commands):
    """One ExifTool command line running all ``commands`` in turn (-execute
    between them): ExifTool is started once, not once per command (0.2 to 1 s
    each). -config has to be the first argument: the one a command asks for is
    moved there (it only adds tag definitions)."""
    config = []
    merged = []
    for index, cmd in enumerate(commands):
        arguments = [str(argument) for argument in cmd[1:]]
        if "-config" in arguments:
            at = arguments.index("-config")
            config = arguments[at:at + 2]
            del arguments[at:at + 2]
        merged += arguments
        if index < len(commands) - 1:
            merged.append("-execute")
    return [commands[0][0], *config, *merged]


@contextmanager
def metadata_batch():
    """Inside the block, the metadata written by copy_metadata and
    xmp_band_metadata waits for the end of the block, where one ExifTool
    process writes everything (same commands, same order). The image files
    have to exist at the end of the block."""
    global _exiftool_batch
    if _exiftool_batch is not None:  # already batching: the outer block writes
        yield
        return
    _exiftool_batch = []
    try:
        yield
    finally:
        commands, _exiftool_batch = _exiftool_batch, None
        if commands:
            subprocess.run(_exiftool_batch_command(commands))



def xmp_band_metadata(pth_src, band_index=1):
    """
    RGB-NIR
    """
    assert band_index in [1, 2, 3, 4]
    band_name, band_central_wavelength, band_sensitivity =[
        ("Red", 668, 0.1462),
        ("Green", 560, 0.285),
        ("Blue", 475, 0.2613),
        ("NIR", 840, 0.169)
    ][band_index-1]
    xmp_conf = osp.join(osp.dirname(__file__), "..", "thirdparty", "exiftool", "xmp.config")
    assert osp.exists(xmp_conf)
    cmd = [
        EXIFTOOLPATH,  "-config",  xmp_conf,
        f"-XMP-camera:BandName={band_name}",
        "-XMP-camera:RigCameraIndex=0",
        f"-XMP-camera:CentralWavelength={band_central_wavelength}",
        f"-XMP-camera:BandSensitivity={band_sensitivity}",
        "-m",
        "-overwrite_original",
        pth_src
    ]
    _run_exiftool(cmd)

# 16 bit images are written without compression: the LZW compression OpenCV
# applies by default makes these noisy images 25% larger than uncompressed
# (28.7 MB instead of 22.5 MB per band) and takes 15 times longer to write.
TIFF_UNCOMPRESSED = [cv2.IMWRITE_TIFF_COMPRESSION, 1]


def to_16bit(data):
    """[0, 1] image to uint16 (clipped), without float64 temporaries."""
    scaled = np.multiply(data, np.float32(2**16-1), dtype=np.float32)
    np.clip(scaled, 0, 2**16-1, out=scaled)
    return scaled.astype(np.uint16)


# RawTherapee 5.10 develops with the sRGB tone curve: the names OutputProfile=AdobeRGB1998 / Linear of the
# .pp3 profiles are unknown to it, it falls back on sRGB (measured: after srgb_to_linear, an image developed
# at -1 EV is exactly half the one at 0 EV). These two functions are the exact sRGB curve and its inverse.
def srgb_to_linear(encoded):
    """sRGB-encoded values in [0, 1] -> linear light (float32, new array)."""
    x = np.atleast_1d(np.asarray(encoded, dtype=np.float32))
    linear = np.add(x, np.float32(0.055), dtype=np.float32)
    linear *= np.float32(1 / 1.055)
    np.maximum(linear, 0, out=linear)
    np.power(linear, np.float32(2.4), out=linear)
    low = x <= np.float32(0.04045)
    linear[low] = x[low] * np.float32(1 / 12.92)
    return linear.reshape(np.shape(encoded))


def linear_to_srgb(linear):
    """Linear light in [0, 1] -> sRGB-encoded values (float32, new array); for display only."""
    x = np.atleast_1d(np.asarray(linear, dtype=np.float32))
    encoded = np.maximum(x, 0).astype(np.float32, copy=False)
    np.power(encoded, np.float32(1 / 2.4), out=encoded)
    encoded *= np.float32(1.055)
    encoded -= np.float32(0.055)
    low = x <= np.float32(0.0031308)
    encoded[low] = x[low] * np.float32(12.92)
    return encoded.reshape(np.shape(linear))


# SJCam black level: RawTherapee does not subtract it, it is still in the developed image. 0.255 is its value
# once sRGB-encoded (the former correction, subtracted after the encoding); the same black in linear light:
SJCAM_BLACK_ENCODED = np.float32(0.255)
SJCAM_BLACK_LINEAR = np.float32(srgb_to_linear(SJCAM_BLACK_ENCODED))
# A gain measured on sRGB-encoded values, as a gain in linear light: gain ** exponent.
SHADING_ENCODED_TO_LINEAR_EXPONENT = 2.2


class Image:
    """
    Fast image class
    image[0] = numpy array , only loaded when accessing , otherwise the path is simply kept
    image[1] = image name
    """
    def __init__(self, dat, name=None, shading_correction=True):
        self.proxy = None
        if isinstance(dat, str) or isinstance(dat, Path):
            if not osp.isfile(dat):
                raise NameError("File %s does not exist"%dat)
            if isinstance(dat, Path):
                dat = str(dat)
            self.path = dat
            self.name = osp.basename(dat)
            self._data = None
            self._lineardata = None
            self.shading_correction = shading_correction
            self.conv_dir = osp.join(osp.dirname(self.path), "_conversion_sjcam")
            # This piece of code is a dirty, the proxies are RGB temporary conversions of raw files
            # The list self.proxy is used to later clear (methode clean_proxy)
            dng_file = osp.join(self.conv_dir, with_suffix_ci(osp.basename(self.path), ".raw", ".dng"))
            proxypth = cached_tif(self.path)
            proxypth_from_dng = cached_tif(dng_file)
            self.proxy = [dng_file, proxypth, proxypth_from_dng]
        else:
            self.path = None
            self._data = dat
            self._lineardata = None
            self.name = name
        if name is not None: self.name = name
        self.date = None
        self.gps = None
        self.camera = None
        self.altitude = None
        self.altitude_ref = None
        self.flight_info = None
        self.loadMetata()

    def save(self, path, gps=None, exif=None):
        if gps is not None:
            self.gps = gps
        if self._data is None:
            self.data
        if path.lower().endswith("jpg"):
            # if self.gps is not None:
            #     gps_exif = dict()
            #     gps_exif[0] = (2, 3, 0, 0)
            #     gps_exif[1] = self.gps["latitude"][0]
            #     gps_exif[2] = ((int(self.gps["latitude"][1]), 1), \
            #                    (int(self.gps["latitude"][2]), 1), \
            #                    (int(self.gps["latitude"][3]*10000), 10000))

            #     gps_exif[3] = self.gps["longitude"][0]
            #     gps_exif[4] = ((int(self.gps["longitude"][1]), 1), \
            #                    (int(self.gps["longitude"][2]), 1), \
            #                    (int(self.gps["longitude"][3]*10000), 10000))
            #     gps_exif[5] = 0
            #     gps_exif[6] = ((int(self.gps["altitude"]*1000), 1000))
            #     exif_dict = dict(GPS=gps_exif)
            #     if exif is not None:
            #         exif_dict = {**exif_dict, **exif}
            #     # print(exif_dict)
            #     exif_bytes = piexif.dump(exif_dict)
            #     PIL.Image.fromarray(self._data).save(path, "jpeg", exif=exif_bytes)
            # else:
            #     image_io.imwrite(path, cv2.cvtColor(self._data, cv2.COLOR_RGB2BGR))
            image_io.imwrite(path, cv2.cvtColor(self._data, cv2.COLOR_RGB2BGR))
        elif path.lower().endswith("tif"):
            image_io.imwrite(path, cv2.cvtColor(to_16bit(self._data), cv2.COLOR_RGB2BGR), TIFF_UNCOMPRESSED)
        if self.path is not None:
            logging.info(f"copy metadata from {self.path} to {path}")
            copy_metadata(self.path, path)
        return
    def save_multispectral(self, path, bands=[1, 2, 3, 4]):
        """bands:
        1 : Red
        2 : Green
        3 : Blue
        4 : NIR 
        """
        assert isinstance(path, Path)
        for ch in range(self._data.shape[2]):
            file_name =  str(path.stem) + f"_{ch+1}"
            pth_channel = (path.parent/ file_name).with_suffix(".tif")
            image_io.imwrite(str(pth_channel), to_16bit(self._data[:, :, ch]), TIFF_UNCOMPRESSED)
            copy_metadata(self.path, pth_channel)
            xmp_band_metadata(pth_channel, band_index=bands[ch])

    def loadMetata(self):
        if self.path is not None:
            prefix = ""
            try:
                if self.path.lower().endswith("dng") or self.path.lower().endswith("raw"):
                    with open(self.path, 'rb') as f:
                        exifTag = exifread.process_file(f)
                    if self.path.lower().endswith("dng"):
                        fligh_info = get_gimbal_info(Path(self.path))
                        self.flight_info = fligh_info
                    prefix = "EXIF "
                else:
                    pimg = PIL.Image.open(self.path)
                    exifTag = {
                        PIL.ExifTags.TAGS[k]: v
                        for k, v in pimg._getexif().items()
                        if k in PIL.ExifTags.TAGS
                    }
            except:
                print(Style.YELLOW + "CANNOT ACCESS EXIF %s"%self.path + Style.RESET)
                return
            try:
                try:
                    maker = str(exifTag['Image Make'])
                    model = str(exifTag['Image Model'])
                except:
                    maker = str(exifTag['Make'])
                    model = str(exifTag['Model'])
                serial_number_tag = exifTag.get(prefix + 'BodySerialNumber')
                serial_number = (
                    str(serial_number_tag) if serial_number_tag is not None else None
                )
                timelapse = 0
                deltatime = 0
                self.camera = {
                    "maker": maker,
                    "model": model,
                    "serial number": serial_number,
                    "timelapse": timelapse,
                    "deltatime": deltatime
                }
            except:
                print(Style.YELLOW + "NO CAMERA IN %s"%self.path + Style.RESET)
                self.camera = None
            try:
                if has_suffix(self.path, "raw"):

                    year, month_date, hours , _ = osp.basename(self.path).split("_")
                    converted_date = datetime.datetime(year=int(year), month=int(month_date[:2]), day=int(month_date[2:]),
                                               hour=int(hours[:2]), minute=int(hours[2:4]),  second=int(hours[4:]))
                    self.date = converted_date
                    logging.info("DATE FROM FILE NAME .RAW  {}".format(self.date))
                else:
                    dateTimeOriginal = str(exifTag[prefix+'DateTimeOriginal'])
                    imgYear = int (dateTimeOriginal[0:4])
                    imgMonth = int (dateTimeOriginal[5:7])
                    imgDay = int (dateTimeOriginal[8:11])
                    imgHour = int (dateTimeOriginal[11:13])
                    imgMin = int (dateTimeOriginal[14:16])
                    imgSecond = int (dateTimeOriginal[17:19])
                    self.date = datetime.datetime(imgYear, imgMonth, imgDay, imgHour, imgMin, imgSecond)
            except:
                print(Style.YELLOW + "NO DATE FOUND IN %s"%self.path + Style.RESET)
                self.date = None

            try:
                dateTime = str(exifTag.get(prefix+'DateTime'))
                self.dateFile = dateTime
            except:
                self.dateFile = None

            try:
                if self.path.lower().endswith("dng"):
                    gpsHemisphere = str(exifTag["GPS GPSLatitudeRef"])
                    gpsLat_str = str(exifTag['GPS GPSLatitude'])[1:-1].split(", ")
                    gpsLat = [
                        int(gpsLat_str[0]),
                        int(gpsLat_str[1]),
                        int(gpsLat_str[2].split("/")[0])/ int(gpsLat_str[2].split("/")[1])
                    ]
                    gpsMeridien = str(exifTag["GPS GPSLongitudeRef"])
                    gpsLong_str = str(exifTag['GPS GPSLongitude'])[1:-1].split(", ")
                    gpsLong = [
                        int(gpsLong_str[0]),
                        int(gpsLong_str[1]),
                        int(gpsLong_str[2].split("/")[0])/ int(gpsLong_str[2].split("/")[1])
                    ]
                    _altitude = str(exifTag["GPS GPSAltitude"]).split("/")
                    if len(_altitude)==1:
                        self.altitude = int(_altitude[0])
                    else:
                        self.altitude = int(_altitude[0])/int(_altitude[1])
                    _altitude_ref = str(exifTag["GPS GPSAltitudeRef"])
                    if _altitude_ref != "0":
                        _altitude_ref = _altitude_ref.split("/")
                        self.altitude_ref = int(_altitude_ref[0])/int(_altitude_ref[1])
                else:
                    gpsHemisphere= exifTag.get(prefix+'GPSInfo').__getitem__(1)
                    gpsLat = [chiffre / (1. * precision) for chiffre, precision in exifTag.get('GPSInfo').__getitem__(2)]
                    gpsMeridien = exifTag.get(prefix+'GPSInfo').__getitem__(3)
                    gpsLong = [chiffre / (1. * precision) for chiffre, precision in exifTag.get('GPSInfo').__getitem__(4)]
                signeLat=-1.  if gpsHemisphere == 'S' else 1.
                signeLong = -1. if gpsMeridien == 'W' else 1.
                gpsLatDD = conversionGPSdms2dd(gpsLat)
                gpsLatitude=[gpsHemisphere, signeLat*gpsLat[0] ,gpsLat[1],gpsLat[2], gpsLatDD]
                gpsLongDD = conversionGPSdms2dd(gpsLong)
                gpsLongitude = [gpsMeridien, signeLong* gpsLong[0], gpsLong[1], gpsLong[2], gpsLongDD]
                self.latitude = gpsLatitude
                self.longitude = gpsLongitude
                self.gps = {"latitude": gpsLatitude, "longitude": gpsLongitude, "altitude": self.altitude}
            except:
                logging.info(Style.YELLOW + "NO GPS DATA FOUND IN %s"%self.path + Style.RESET)
                self.gps = None

    def get_lineardata(self):
        self.get_data()
        return self._lineardata
    lineardata = property(get_lineardata)
    
    def convert_sjcam_dng(self, dng_file):
        rawimg, proxypth = load_dng(dng_file, template="SJCAM.pp3")
        self.proxy = [dng_file, proxypth]
        # linear light: the sRGB curve inverted, then the black removed (it is an offset in linear light only)
        linear = srgb_to_linear(rawimg) if cf.LINEAR_BANDS else None
        if linear is not None:
            linear -= SJCAM_BLACK_LINEAR
        rawimg -= SJCAM_BLACK_ENCODED   # display / alignment image: unchanged
        if self.shading_correction:
            global shading_correction_M20
            if shading_correction_M20 is None:
                shading_correction_M20 = get_polar_shading_map(
                    img_shape=rawimg.shape,
                    calib=SJCAM_M20_PROFILE_CONTROL_POINTS
                ).astype(np.float32)
                # print("LOADING SHADING CALIB")
            rawimg *= shading_correction_M20
            # The map was measured on (encoded - 0.255), which is proportional to the linear signal within
            # a few % at the NIR levels (tangent of the sRGB curve at the black level): a linear gain.
            if linear is not None:
                linear *= shading_correction_M20
        np.clip(rawimg, 0., 1., out=rawimg)
        # self._data = ((rawimg.clip(0., 1.)**(gamma)).clip(0., 1.)*255).astype(np.uint8)
        self._data = contrast_stretching_8bit(rawimg)[0]
        if linear is not None:
            del rawimg
            np.clip(linear, 0., 1., out=linear)
            self._lineardata = linear
        else:
            self._lineardata = rawimg
    
    def get_data(self):
        if self._data is None:
            assert osp.exists(self.path), "%s not an image"%self.path
# ---------------------------------------------------------------------------------------------------- DJI Mavic Air RAW
            if str.lower(osp.basename(self.path)).endswith("dng"):
                if "NIR" in osp.basename(self.path): # New case for pre-computed SJCam
                    self.convert_sjcam_dng(self.path)
                else:
                    rawimg, proxypth = load_dng(self.path, template="DJI_neutral.pp3") # COLOR MATRIX IS APPLIED, sRGB-ENCODED
                    self.proxy = [proxypth]
                    linear = srgb_to_linear(rawimg) if cf.LINEAR_BANDS else None
                    # lens shading correction for DJI
                    if self.shading_correction:
                        global shading_correction_DJI, shading_correction_DJI_linear
                        if shading_correction_DJI is None:
                            shading_correction_DJI = np.load(
                                osp.abspath(osp.join(osp.dirname(__file__), "..", "calibration", "DJI_RAW",
                                                    "shading_calibration.npy"))
                            )
                            shading_correction_DJI = cv2.resize(
                                shading_correction_DJI, (rawimg.shape[1], rawimg.shape[0])).astype(np.float32)
                            # The map was measured on sRGB-encoded values: there a gain g is, in linear light,
                            # a gain of about g**2.2 (slope of the sRGB curve in a log-log plot, 2.16 to 2.25
                            # over the encoded values 0.5 to 0.8).
                            shading_correction_DJI_linear = np.power(
                                shading_correction_DJI, np.float32(SHADING_ENCODED_TO_LINEAR_EXPONENT))
                        rawimg *= shading_correction_DJI
                        np.clip(rawimg, 0., 1., out=rawimg)
                        if linear is not None:
                            linear *= shading_correction_DJI_linear
                    # self._data = ((rawimg**(gamma)).clip(0., 1.)*255).astype(np.uint8)
                    self._data = contrast_stretching_8bit(rawimg.clip(0., 1.))[0]
                    if linear is not None:
                        del rawimg
                        np.clip(linear, 0., 1., out=linear)
                        self._lineardata = linear
                    else:
                        self._lineardata = rawimg
# -------------------------------------------------------------------------------------------------------- SJCAM M20 RAW
            elif str.lower(osp.basename(self.path)).endswith("raw"):
                conv_dir = self.conv_dir
                if not osp.isdir(conv_dir):
                    mkdir(conv_dir)
                dng_file = osp.join(conv_dir, with_suffix_ci(osp.basename(self.path), ".raw", ".dng"))
                if not osp.isfile(dng_file):
                    assert osp.isfile(self.path), f"No input raw file {self.path}"
                    sjcam_converter = cf.require_tool("SJCONVERTERPATH")
                    subprocess.call([sjcam_converter, "-o", conv_dir, osp.abspath(self.path)])
                assert osp.isfile(dng_file), "RAW file not converted into DNG!"
                self.convert_sjcam_dng(dng_file)
            elif str.lower(osp.basename(self.path)).endswith("tif") or str.lower(osp.basename(self.path)).endswith("tiff"):
                linear_data = load_tif(self.path)
                self._lineardata = linear_data
                self._data = contrast_stretching_8bit(linear_data.clip(0., 1.))[0]
                # self._data = ((linear_data**(gamma)).clip(0., 1.)*255).astype(np.uint8)
            else:
                self._data = cv2.cvtColor(image_io.imread(self.path), cv2.COLOR_BGR2RGB)/(2**8-1)  #LOAD AS A RGB CLASSIC ARRAY
                self._lineardata = self._data  # simply fake linear data...
        else:
            pass
            # print("Reaccessing image %s"%self.path)
        return self._data

    def set_data(self, value):
        self._data = value
    data = property(get_data, set_data)

    def __getitem__(self, item):
        if item == 0:
            # print("ACESS IMAGE CONTENT!")
            return self.data
        if item == 1:
            return  self.name

    def clear(self):
        self._data = None

    def isempty(self):
        return self._data is None

    def __repr__(self):
        prettyName = ""
        if self.date is not None:
            prettyName+= "Shot on %s ."%(self.date)
        if self.gps is not None:
            latitude  = self.gps["latitude"]
            longitude = self.gps["longitude"]
            prettyName+= "%s %.5f ° | %s %.5f °" % (
                latitude[0], latitude[4], longitude[0], longitude[4]
            )
        return prettyName

    def show(self):
        show(self.data, self.name + "\n" + self.__repr__())

    def channelshow(self, channels = ["Red", "Green","Blue"]):
        """
               Visualize eache colors channel and its own histogram
               |    Red   | Green |   Blue  |
               |   histR  | histG |  histB  |

               Available color scales available in pyplot
                 autumn, bone, cool, copper, flag, gray, hot, hsv, jet, pink, prism, spring, summer, winter.
        :param channels: Naming of channels for custom naming vizualization
        :return:
        """
        plt.figure(figsize=(18, 9))
        listColor = ['red', 'green', 'blue']
        histl = [cv2.calcHist([self.data], [ch], None, [256], [0, 256]) for ch, _cname in enumerate(channels)]
        for ch, cname in enumerate(channels):
            plt.subplot(2, 3, 1 + ch)
            plt.imshow(self.data[:,:,ch], cmap=plt.cm.gray)
            plt.colorbar()
            plt.subplot(2, 3, 4 + ch)
            plt.plot(histl[ch], color=listColor[ch%len(listColor)])
            plt.title(cname)
        plt.suptitle(self.name + "\n" + self.__repr__())
        plt.show()

    def resize(self, coefResize=None):
        if coefResize is not None and coefResize != 1.:
            self.data = cv2.resize(
                self.data,
                None,
                fx = coefResize,
                fy = coefResize,
                interpolation = cv2.INTER_CUBIC
            )

    def hsv(self):
        self.data = cv2.cvtColor(self.data, cv2.COLOR_RGB2HSV)

    def clean_proxy(self):
        if self.proxy is None:
            return
        for img_pth in self.proxy:
            if os.path.isfile(img_pth):
                logging.info(f"CLEANING {img_pth}")
                os.remove(img_pth)


def loadimage(imgpth, numpyMode=True):
    """
    @todo: enrich with an image class
    :param imgpth: list of paths to jpg images
    :return: list of RGB arrays (cv2 bgr to rgb conversion is performed)
    """
    if not isinstance(imgpth, list): imgpth = [imgpth,]
    if numpyMode:
        return [cv2.cvtColor(image_io.imread(img), cv2.COLOR_BGR2RGB) for img in imgpth]
    else:
        return [image_io.imread(img) for img in imgpth]


def show(img, title=None, compare=True, block=True, suptitle=None, figsize=None, save=None):
    """
    Display matplolib image or a 1D or 2D comparison between images

    Side by side image mode
    -----------------------
    [(image A, "title A") , (image B, "title B"), (image C, None), image D]

    Grid image mode
    -----------------------
    [(image top left   , "title A") , (image top    right, "title B")]
    [(image middle left, "title C") , (image middle right, "title D")]
    [(image bottom left, "title E") , (image bottom right, "title F")]

    :param img: RGB image / list of RGB images / lisst of list in a 2D array fashion
    :param title: [optional] not necessary if the tuple (image, title) is used
    :param compare: disable only to display each image sequentially rather than in a side by side comparison fashion
    :param block: True by default, if False, shows plot only at the end
    :param suptitle: main title of the plot / window
    """
    if not isinstance(img, list) : img = [img,]
    if title is None and any(map(lambda x:isinstance(x, tuple), img)): # Handle empty (None) images or empty titles
        title = [None if (im is None or not ((isinstance(im, tuple) or isinstance(im, list)) and len(im)>=2)) else im[1] for im in img]
        img   = [im if (im is None or not ((isinstance(im, tuple) or isinstance(im, list)) and len(im)>=1)) else im[0] for im in img]
    if not isinstance(title, list): title = len(img)*[title]
    assert len(title)==len(img)
    if compare: plt.figure(num=suptitle, figsize=figsize)
    for idy, im in enumerate(img):
        if isinstance(im, list): #2D comparison array:
            xlen = max(map(lambda x:len(x), img))
            for idx, ima in enumerate(im):
                if (isinstance(ima, list) or isinstance(ima, tuple)) and len(ima) == 2: implt = ima[0]; titl = ima[1]
                else: implt = ima; titl = None
                if compare: plt.subplot(len(img), xlen, xlen*idy+1 + idx)
                else: plt.figure(num=("" if suptitle is None else suptitle) +(" %d %d "%(idy, idx) if titl is None else (" " + titl)))
                if implt is not None:
                    if isinstance(implt, Image):
                        plt.imshow(implt.data)
                        if titl is None: titl=implt.name
                    else: plt.imshow(implt)
                if titl is not None: plt.title(titl)
                plt.axis('off')
                if not compare: plt.show(block=block)
        else: #1 row comparison
            # assert len(im.shape)==3
            titl = title[idy]
            if compare: plt.subplot(1, len(img), idy+1)
            else: plt.figure(num=("" if suptitle is None else suptitle) +(" %d"%idy if titl is None else (" " + titl)))
            if im is not None:
                if isinstance(im, Image):
                    plt.imshow(im.data)
                    if titl is None: titl=im.name
                else: plt.imshow(im)
            if titl is not None: plt.title(titl)
            plt.axis('off')
            if not compare: plt.show(block=block)
    if suptitle is not None: plt.suptitle(suptitle)
    if save is not None: plt.savefig(save); plt.close();return
    if compare: plt.show(block=block)


def applycolormatrix(img, cm=np.eye(3)):
    """
    apply 3x3 color matrix on 8 bits RGB images

    [ rr  rg  rb]   | R |       [ rr * R + rg * g * rb * B ]
    [ gr  gg  gb] * | G |    =  [ gr * R + gg * g * gb * B ]
    [ br  bg  bb]   | B |       [ br * R + bg * g * bb * B ]

    - 3x3 identity will perform no color correction.
    - color permutation (switch Red and Blue)
    [0 0 1]
    [0 1 0]
    [1 0 0]
    :param img: NxMx3 RGB image
    :param cm: 3x3 matrix or list of 3 elements for white balance (diagonal) coefficients or single float to amplify
    :return:
    """
    if isinstance(cm, float): cm = cm*np.eye(3)
    if isinstance(cm, list): cm = np.array(cm)
    ndim =  len(cm.shape)
    if ndim==1:
        assert cm.shape[0] == 3, "cannot initialize diagonal matrix"
        cm = np.diag(cm)
    imgcm = np.dot(img, 1.*cm.T).clip(0,255).astype(np.uint8)
    return imgcm
