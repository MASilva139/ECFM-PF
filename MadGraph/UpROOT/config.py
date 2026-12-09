from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
TEXT_DIR = ROOT_DIR / "MadGraph/assets/txt"
PARQUET_DIR = ROOT_DIR / "MadGraph/assets/parquet"
ANALYSIS_DIR = ROOT_DIR / "MadGraph/analysis"
FIG_DIR = ROOT_DIR / "MadGraph/assets/images"
FIG_DIR_01 = FIG_DIR / "b2hhh"
FIG_DIR_02 = FIG_DIR / "delphes"

B2HHH_DATA = FIG_DIR_01 / "Data"
B2HHH_SIM = FIG_DIR_01 / "Sim"
DNVTUPLE = FIG_DIR / "dnvtuple"
SM_DELPHES = FIG_DIR_02 / 'sm_model'
SMF_DELPHES = FIG_DIR_02 / 'smf_model'
DPM_DELPHES = FIG_DIR_02 / 'dp_model'

#########################################
############# SM Model ##################
#########################################
DELPHES_SM01 = SM_DELPHES / "c01"
DELPHES_SM02 = SM_DELPHES / "c02"
DELPHES_SM03 = SM_DELPHES / "c03"
DELPHES_SM04 = SM_DELPHES / "c04"
DELPHES_SM05 = SM_DELPHES / "c05"

#########################################
########### SM-Full Model ###############
#########################################
DELPHES_SMF01 = SMF_DELPHES / "c01"
DELPHES_SMF02 = SMF_DELPHES / "c02"
DELPHES_SMF03 = SMF_DELPHES / "c03"
DELPHES_SMF04 = SMF_DELPHES / "c04"
DELPHES_SMF05 = SMF_DELPHES / "c05"

############################################
############ Dark Photon Model #############
############################################
DELPHES_DP00 = DPM_DELPHES / "c00"
DELPHES_DP01 = DPM_DELPHES / "c01"
DELPHES_DP02 = DPM_DELPHES / "c02"
DELPHES_DP03 = DPM_DELPHES / "c03"
DELPHES_DP03_P = DPM_DELPHES / "c03_p"
DELPHES_DP04 = DPM_DELPHES / "c04"
DELPHES_DP05 = DPM_DELPHES / "c05"

# Masa invariante B2HHH [MeV/c2]
mK = 493.677
mPi = 139.570

MASS_MIN = 5100.0   # [MeV/c2]
MASS_MAX = 5500.0   # [MeV/c2]
N_BINS = 80
BIN_WIDTH = (MASS_MAX - MASS_MIN)/N_BINS
MASS_CENTER = (MASS_MAX + MASS_MIN)/2.0

DARK_BACKGROUND = "#111111"
LIGHT_BACKGROUND = "#ffffff"
LIGHT_TEXT = "#F2F2F2"
GOLD01 = "#D4AF37"
BLUE01 = "#4C78A8"
GREEN01 = "#59A14F"
RED00 = "#E15759"
RED01 = "#B80A0A"

ROOT_DATASETS = {
    "dvntuple_01": (
        "00334560_00000001_1.dvntuple.root",
        "00334560_00000002_1.dvntuple.root",
        "00334564_00000001_1.dvntuple.root",
        "00334565_00000001_1.dvntuple.root",
        "00334566_00000001_1.dvntuple.root",
    ),
    "b2hhh": (
        "B2HHH_MagnetUp.root",
        "B2HHH_MagnetDown.root",
    ),
    "tt": (
        "MG5_pp_tt_10k_n1GeV.root",
    ),
    "mpmm_70GeV": (
        "MG5_pp_mpmm_100k_70GeV_01.root",
        "MG5_pp_mpmm_100k_70GeV_02.root",
        "MG5_pp_mpmm_100k_70GeV_03.root",
    ),
    "dimuons_70GeV": (
        "MG5_pp_dimuons_100k_70GeV_01.root",
        "MG5_pp_dimuons_100k_70GeV_02.root",
        "MG5_pp_dimuons_100k_70GeV_03.root",
    ),
    "mpmm_50k_10": (    # Archivo sm restringido (original)
        "MG5_pp_mpmm_50k_10GeV.root",
        "MG5_pp_mpmm_50k_10GeV_2.root",
    ),
    "dimuons_50k_10": ( # Archivo sm-full
        "MG5_pp_dimuons_50k_10GeV.root",
        "MG5_pp_dimuons_50k_10GeV_2.root",
    ),
    "mpmm02_70GeV": (
        "MG5_pp_mpmm02_70GeV_01.root",
        "MG5_pp_mpmm02_70GeV_02.root",
    ),
    "dimuons02_70GeV": (
        "MG5_pp_dimuons02_70GeV_01.root",
        "MG5_pp_dimuons02_70GeV_02.root",
    ),
    "dimuons03": (
        "MG5_pp_dimuons03_200k_01.root",
        "MG5_pp_dimuons03_200k_02.root",
        "MG5_pp_dimuons03_200k_03.root",
        "MG5_pp_dimuons03_200k_04.root",
        "MG5_pp_dimuons03_200k_05.root",
    ),
    "hahm00": (
        "HAHM00.root",
    ),
    "hahm01": (
        "HAHM01_01.root",
        "HAHM01_02.root",
    ),
    "hahm02": (
        "HAHM02_01.root",
        "HAHM02_02.root",
        "HAHM02_03.root",
    ),
    "hahm03-00": (
        "HAHM03-00.root",
    ),
    "hahm03": (
        "HAHM03_01.root",
        "HAHM03_02.root",
        "HAHM03_03.root",
        "HAHM03_04.root",
        "HAHM03_05.root",
        "HAHM03_06.root",
        "HAHM03_07.root",
    ),
    #################################################
    ############### Archivos planos #################
    #################################################
    "mpmm_70GeV_p": (
        "mpmm_70GeV_pandas.root",
    ),
    "dimuons_70GeV_p": (
        "dimuons_70GeV_pandas.root",
    ),
    "mpmm_50k_10_p": (    # Archivo sm restringido (original)
        "mpmm_50k_10_pandas.root",
    ),
    "dimuons_50k_10_p": ( # Archivo sm-full
        "dimuons_50k_10_pandas.root",
    ),
    "mpmm02_70GeV_p": (
        "mpmm02_70GeV_pandas.root",
    ),
    "dimuons02_70GeV_p": (
        "dimuons02_70GeV_pandas.root",
    ),
    "dimuons03_p": (
        "dimuons03_pandas.root",
    ),
    "hahm00_p": (
        "hahm00_pandas.root",
    ),
    "hahm01_p": (
        "hahm01_pandas.root",
    ),
    "hahm02_p": (
        "hahm02_pandas.root",
    ),
    "hahm03-00_p": (
        "hahm03-00_pandas.root",
    ),
    "hahm03_p": (
        "hahm03_pandas.root",
    ),
}

ROOT_FILES = {
    dataset: tuple(DATA_DIR / filename for filename in filenames)
    for dataset, filenames in ROOT_DATASETS.items()
}

PREFERRED_TREES = (
    'Btree/DecayTree',
    'Delphes',
    'DecayTree'
)

CONFIGURATIONS = {
    'sm01_10GeV': {
        'raw_dataset': 'mpmm_50k_10',
        'flat_dataset': 'mpmm_50k_10_p',
        'plot_data': 'dsm01',
        'target_mass': 10.0,
        'mass_range': (0.00, 25.0),
        'fit_window': (0.00, 12.0)
    },
    'sm01_70GeV': {
        'raw_dataset': 'mpmm_70GeV',
        'flat_dataset': 'mpmm_70GeV_p',
        'plot_data': 'dsm01',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    'smf01_10GeV': {
        'raw_dataset': 'dimuons_50k_10',
        'flat_dataset': 'dimuons_50k_10_p',
        'plot_data': 'dsmf01',
        'target_mass': 10.0,
        'mass_range': (0.00, 25.0),
        'fit_window': (0.00, 12.0)
    },
    'smf01_70GeV': {
        'raw_dataset': 'dimuons_70GeV',
        'flat_dataset': 'dimuons_70GeV_p',
        'plot_data': 'dsmf01',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    'sm02_70GeV': {
        'raw_dataset': 'mpmm02_70GeV',
        'flat_dataset': 'mpmm02_70GeV_p',
        'plot_data': 'dsm02',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    'smf02_70GeV': {
        'raw_dataset': 'dimuons02_70GeV',
        'flat_dataset': 'dimuons02_70GeV_p',
        'plot_data': 'dsmf02',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    'smf03': {
        'raw_dataset': 'dimuons03',
        'flat_dataset': 'dimuons03_p',
        'plot_data': 'dsmf03',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    ###############################################
    ################# p p → dp dp #################
    ###############################################
    'dp00': {
        'raw_dataset': 'hahm00',
        'flat_dataset': 'hahm00_p',
        'plot_data': 'dp00',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    'dp01': {
        'raw_dataset': 'hahm01',
        'flat_dataset': 'hahm01_p',
        'plot_data': 'dp01',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    ###############################################
    ################ p p → mu+ mu- ################
    ###############################################
    'dp02': {
        'raw_dataset': 'hahm02',
        'flat_dataset': 'hahm02_p',
        'plot_data': 'dp02',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    ################################################
    ############## p p → dp → mu+ mu- ##############
    ################################################
    'dp03_p': {
        'raw_dataset': 'hahm03-00',
        'flat_dataset': 'hahm03-00_p',
        'plot_data': 'dp03_p',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
    'dp03': {
        'raw_dataset': 'hahm03',
        'flat_dataset': 'hahm03_p',
        'plot_data': 'dp03',
        'target_mass': 70.0,
        'mass_range': (0.00, 100.0),
        'fit_window': (65.0, 75.0)
    },
}