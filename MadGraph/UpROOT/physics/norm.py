from typing import NamedTuple
import numpy as np
import pandas as pd

##################################################################
##################### Sección eficaz en [pb] #####################
##################################################################
background_cross_section = [6.062e+04, 6.058e+04, 6.057e+04, 6.058e+04, 6.059e+04]
background_uncertainty_cross_section = [28.0, 28.0, 28.89, 27.79, 23.73]
signal_cross_section = [0.7508, 0.7509, 0.7504, 0.7513, 0.7509, 0.751, 0.7506]
signal_uncertainty_cross_section = [0.0003485, 0.0003442, 0.0003547, 0.0003531, 0.0003575, 0.0003598, 0.0003583]

class cross_section(NamedTuple):
    sigma_pb: float
    error_pb: float
    chi2: float
    dof: int

def get_cs(sections_pb, errors_pb) -> cross_section:
    values = np.asarray(sections_pb, dtype='float64')
    errors = np.asarray(errors_pb, dtype='float64')
    precision = 1.0 / errors**2
    mean = np.average(values, weights=precision)
    error = 1.0 / np.sqrt(precision.sum())
    chi2 = np.sum(((values - mean) / errors)**2)
    dof = len(values) - 1
    return cross_section(mean, error, chi2, dof)

def normalize_events(events: pd.DataFrame, sigma_pb: float) -> pd.DataFrame:
    keys = ['source_file_id', 'event_id']
    if events[keys].isna().any().any() or events.duplicated(keys).any():
        raise ValueError('Events debe contener una fila por evento')
    run = events['source_file_id']
    g = events['event_weight'].astype('float64')
    run_sum = g.groupby(run).transform('sum')
    if run_sum.sum() == 0:
        raise ValueError('Corrida de pesos nominales igual a cero.')
    rel_weight = (g / run_sum) / run.nunique()
    norm_weight = events.assign(rel_weight=rel_weight, weight_pb=sigma_pb * rel_weight)
    return norm_weight

def normalized_histogram(values, weights_pb, bins) -> pd.DataFrame:
    values = np.asarray(values, dtype='float64')
    weights = np.asarray(weights_pb, dtype='float64')
    bins = np.asarray(bins, dtype='float64')
    inch = np.diff(bins)
    sigma_bin, _ = np.histogram(values, bins=bins, weights=weights)
    return pd.DataFrame({
        'x_min': bins[:-1],
        'x_max': bins[1:],
        'sigma_bin_pb': sigma_bin,
        'dsigma_dx': sigma_bin / inch
    })

if __name__ == '__main__':
    muestras = (
        ('Fondo (background)', background_cross_section, background_uncertainty_cross_section),
        ('Señal (signal)', signal_cross_section, signal_uncertainty_cross_section)
    )
    for name, sections, errors in muestras:
        result = get_cs(sections, errors)
        print(f'{name} -> σ = {result.sigma_pb:.4f} ± {result.error_pb:.4f} pb')
        print(f'χ² = {result.chi2:.4f},             dof = {result.dof}')
