# pipelines/delphes
from collections.abc import Callable, Iterable, Sequence, Mapping
from typing import Literal
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings

def prepare_dimuon_analysis(
    muons: pd.DataFrame,
    *,
    events: pd.DataFrame | None = None,
    min_muon_pt: float = 0.0,
    max_abs_muon_eta: float | None = None,
    max_isolation: float | None = None,
    mass_window: tuple[float, float] | None = None,
    max_delta_r: float | None = None,
    leading_pt: bool = False,
) -> pd.DataFrame:
    from ..physics import delphes as phy
    selected_muons = phy.select_muons(
        muons,
        min_pt=min_muon_pt,
        max_abs_eta=max_abs_muon_eta,
        max_isolation=max_isolation
    )
    if leading_pt:
        selected_muons = phy.select_leading_muons(selected_muons)
    dimuons = phy.build_dimuons(selected_muons, events=events)
    dimuons = phy.calc_dimuon_observables(dimuons)
    dimuons = phy.select_dimuons(
        dimuons,
        mass_window=mass_window,
        min_muon_pt=min_muon_pt,
        max_abs_muon_eta=max_abs_muon_eta,
        max_delta_r=max_delta_r,
        max_isolation=max_isolation
    )
    return dimuons

def prepare_particle_analysis(
    particles: pd.DataFrame,
    *,
    pid: int,
    status: int | Iterable[int] | None = None,
    events: pd.DataFrame | None = None,
    require_two: bool = True,
) -> dict[str, object]:
    from ..physics import delphes as phy
    selected_particles = phy.select_particles(particles, pid, status=status)
    particle_pairs = phy.build_particle_pairs(particles, pid=pid, status=status, require_two=require_two)
    summary = phy.summarize_mediator(particles, pid=pid, status=status)
    if events is not None:
        keys = [column for column in ("source_file_id", "event_id") if column in events.columns]
        if "event_id" not in keys:
            raise KeyError("prepare_particle_analysis: Events requiere event_id.")
        total_events = int(events[keys].drop_duplicates().shape[0])
        summary["n_total_events"] = total_events
        summary["fraction_total_events_with_particle"] = (summary["n_events_with_particle"] / total_events if total_events else float("nan"))
    summary["n_particle_pairs"] = int(len(particle_pairs))
    return {
        "particles": selected_particles,
        "particle_pairs": particle_pairs,
        "summary": summary
    }

def prepare_truth_mediator_pair_analysis(
    particles: pd.DataFrame,
    *,
    parent_pid: int,
    status: int | Iterable[int] | None = 23,
    **kwargs,
) -> dict[str, object]:
    return prepare_particle_analysis(particles, pid=parent_pid, status=status, **kwargs)

def prepare_zp_pair_analysis(
    particles: pd.DataFrame,
    *,
    zp_pid: int = 1023,
    status: int | Iterable[int] | None = 23,
    **kwargs,
) -> dict[str, object]:
    return prepare_particle_analysis(particles, pid=zp_pid, status=status, **kwargs)

def norm_analysis(
    events: pd.DataFrame,
    dimuons: pd.DataFrame,
    type_model: Literal['Signal', 'Background'] = 'Signal',
    *,
    mass_range: tuple[float, float] | None = None,
    bins: int = 100,
    logarithmic: bool = False
) -> dict[str, object]:
    from ..physics import norm
    if type_model == 'Signal':
        values = norm.signal_cross_section
        errors = norm.signal_uncertainty_cross_section
    elif type_model == 'Background':
        values = norm.background_cross_section
        errors = norm.background_uncertainty_cross_section
    else:
        raise ValueError(f"norm_analysis: type_model debe ser 'Signal' o 'Background'.")
    cross_section = norm.get_cs(values, errors)
    normalized_events = norm.normalize_events(events, cross_section.sigma_pb)
    keys = ['event_id']
    if 'source_file_id' in dimuons.columns:
        keys = ['source_file_id', 'event_id']
    elif normalized_events['event_id'].duplicated().any():
        raise ValueError('Falta columna source_file_id en dimuons')
    weight_columns = ['rel_weight', 'weight_pb']
    weight_table = normalized_events[['source_file_id', 'event_id', *weight_columns]]
    normalized_dimuons = dimuons.drop(columns=weight_columns, errors='ignore').join(weight_table.set_index(keys), on=keys, how='left', validate='many_to_one')
    if normalized_dimuons['weight_pb'].isna().any():
        raise ValueError('Hay dimuones cuyo evento de origen no figura en events.')
    from ..plotting.common import histogram_bins 
    edges = histogram_bins(dimuons['dimuon_mass'], bins=bins, value_range=mass_range, logarithmic=logarithmic)
    histogram = norm.normalized_histogram(normalized_dimuons['dimuon_mass'], normalized_dimuons['weight_pb'], edges)
    return {
        'type_model': type_model,
        'cross_section': cross_section,
        'events': normalized_events,
        'dimuons': normalized_dimuons,
        'mass_edges': edges,
        'histogram': histogram
    }

def _samples(analyses: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    if 'cross_section' in analyses:
        return {str(analyses.get('type_model', 'muestra')).lower(): analyses}
    return dict(analyses)

def cross_section_summary(analyses: Mapping[str, object]) -> pd.DataFrame:
    rows = []
    for name, result in _samples(analyses).items():
        cs = result['cross_section']
        rows.append({
            'muestra': name,
            'corridas': cs.dof + 1,
            'sigma_pb': cs.sigma_pb,
            'error_pb': cs.error_pb,
            'chi2': cs.chi2,
            'dof': cs.dof
        })
    return pd.DataFrame(rows)

def run_events_summary(analyses: Mapping[str, object]) -> pd.DataFrame:
    samples = _samples(analyses)
    per_run: dict[str, np.ndarray] = {}
    for name, result in samples.items():
        events = result['events']
        if 'source_file_id' in events.columns:
            counts = events.groupby('source_file_id').size().sort_index().to_numpy()
        else:
            counts = np.array([len(events)])
        per_run[name] = counts
        n_cs_runs = result['cross_section'].dof + 1
        if len(counts) != n_cs_runs:
            warnings.warn(
                f"{name}: {len(counts)} archivos ROOT, pero σ se combinó con {n_cs_runs} corridas.",
                stacklevel=2
            )
    n_max = max(len(counts) for counts in per_run.values())
    run_columns = [f'C{i+1} [eventos]' for i in range(n_max)]
    rows = []
    for name, counts in per_run.items():
        padded = [int(c) for c in counts] + [pd.NA] * (n_max - len(counts))
        # rows.append([name, *padded])
        rows.append([name, *padded, int(counts.sum())])
    # columns = ['muestra', *[f'C{i + 1} [eventos]' for i in range(n_max)]]
    # table = pd.DataFrame(rows, columns=columns)
    table = pd.DataFrame(rows, columns=['muestra', *run_columns, 'Total'])
    # table[columns[1:]] = table[columns[1:]].astype('Int64')
    table[[*run_columns, 'Total']] = table[[*run_columns, 'Total']].astype('Int64')
    return table

def data_summary(analyses: Mapping[str, object]) -> pd.DataFrame:
    xs = cross_section_summary(analyses)[['muestra', 'sigma_pb', 'error_pb']]
    totals = run_events_summary(analyses)[['muestra', 'Total']]
    data = xs.merge(totals, on='muestra', how='left', validate='one_to_one')
    data = data.rename(columns={'Total': 'n_total'})
    data['L_nom_fb'] = (data['n_total'].astype('float64') / data['sigma_pb']) / 1000.0   # pb^-1 -> fb^-1
    return data

def print_normalization_tables(analyses: Mapping[str, object]) -> None:
    xs_raw = cross_section_summary(analyses)
    runs_raw = run_events_summary(analyses)
    data_raw = data_summary(analyses)
    xs = xs_raw.rename(columns={
        'muestra': 'Muestra',
        'corridas': 'Corridas',
        'sigma_pb': r'σ̄ [pb]',
        'error_pb': r'δσ̄ [pb]',
        'chi2': r'χ²',
        'dof': 'dof'
    })
    print('Secciones eficaces combinadas\n')
    print(xs.to_string(
        index=False,
        formatters={
            r'σ̄ [pb]': '{:.15f}'.format,
            r'δσ̄ [pb]': '{:.15f}'.format,
            r'χ²': '{:.7f}'.format
        }
    ))
    runs = runs_raw.rename(columns={'muestra': 'Muestra'})
    shown = runs.apply(lambda col: col if col.name == 'Muestra' else col.map(lambda v: '' if pd.isna(v) else f'{int(v):,}'))
    print('\nEventos por corrida (archivo ROOT)\n')
    print(shown.to_string(index=False))
    data = data_raw.rename(columns={
        'muestra': 'Muestra',
        'sigma_pb': r'σ̄ [pb]',
        'error_pb': r'δσ̄ [pb]',
        'n_total': 'N total',
        'L_nom_fb': r'L_nom [fb⁻¹]'
    })
    print('\nDatos y luminosidad nominal')
    print(data.to_string(
        index=False,
        formatters={
            r'σ̄ [pb]': '{:.15f}'.format,
            r'δσ̄ [pb]': '{:.15f}'.format,
            'N total': '{:,}'.format,
            r'L_nom [fb⁻¹]': '{:.9f}'.format
        }
    ))