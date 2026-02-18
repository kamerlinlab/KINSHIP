#!/usr/bin/env python
"""
AP-Net Per-Pair Energy Demonstration

This script demonstrates AP-Net's ability to predict per-atom-pair interaction
energies, which is the key feature we want to leverage for KINSHIP integration.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import tensorflow as tf
tf.keras.backend.set_floatx('float64')

import util
from util import get_dataset, inflate, make_model


def main():
    # Load one sample to show structure
    df = pd.read_pickle('datasets/nma-testing/dimers.pkl')
    sample = df.iloc[0]

    print('=' * 60)
    print('AP-Net Per-Pair Energy Analysis')
    print('=' * 60)
    print(f'\nSample dimer:')
    print(f'  Monomer A: {len(sample["ZA"])} atoms')
    print(f'  Monomer B: {len(sample["ZB"])} atoms')
    print(f'  Total atom pairs: {len(sample["ZA"]) * len(sample["ZB"])}')
    print(f'\nActual SAPT0 energies (kcal/mol):')
    print(f'  Elst: {sample["Elst"]:8.4f}')
    print(f'  Exch: {sample["Exch"]:8.4f}')
    print(f'  Ind:  {sample["Ind"]:8.4f}')
    print(f'  Disp: {sample["Disp"]:8.4f}')
    print(f'  Total:{sample["Total"]:8.4f}')

    # Load the preprocessed dataset
    print('\n' + '=' * 60)
    print('Loading dataset with precomputed features...')
    ZA, ZB, GA, GB, IA, IB, RAB, y = get_dataset('nma-testing', 'Elst')
    print(f'Loaded {len(y)} dimers')

    # Take first dimer
    idx = 0
    za, zb = ZA[idx], ZB[idx]
    ga, gb = GA[idx], GB[idx]
    ia, ib = IA[idx], IB[idx]
    rab = RAB[idx]
    label = y[idx]

    # Inflate for pairwise predictions (this is what infer_sapt.py does!)
    GAi, GBi = inflate(ga, gb)

    print(f'\nFirst dimer after inflate:')
    print(f'  za shape: {za.shape}')
    print(f'  GAi shape: {GAi.shape}')
    print(f'  rab shape: {rab.shape}')

    # Load model - create architecture first, then load weights
    component = 'Elst'
    print(f'\nLoading {component} model ensemble...')
    models = []
    for i in range(1, 9):
        model = make_model(component)  # Create model architecture
        model.load_weights(f'./models/{component}_paper{i}/model.h5')  # Load only weights
        models.append(model)
    print(f'Loaded {len(models)} models')

    # Predict per-pair energies (following infer_sapt.py pattern)
    print('\n' + '=' * 60)
    print('Predicting per-atom-pair energies...')
    all_pair_energies = []
    for model in models:
        pair_energies = model([za, zb, rab, GAi, GBi, ia, ib]).numpy().flatten()
        all_pair_energies.append(pair_energies)

    # Average across ensemble
    avg_pair_energies = np.mean(all_pair_energies, axis=0)
    n_pairs = len(avg_pair_energies)

    print(f'\nPer-pair energy array shape: {avg_pair_energies.shape}')
    print(f'Number of atom pairs: {n_pairs}')
    print(f'Sum of all pair energies: {np.sum(avg_pair_energies):.4f} kcal/mol')
    print(f'Actual Elst energy:       {label:.4f} kcal/mol')
    print(f'Error:                    {np.sum(avg_pair_energies) - label:.4f} kcal/mol')

    # Element names
    elem_names = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 16: 'S'}
    ZA_orig = sample['ZA']
    ZB_orig = sample['ZB']
    NA, NB = len(ZA_orig), len(ZB_orig)

    # Find top contributing pairs
    print('\n' + '=' * 60)
    print('Top 10 most ATTRACTIVE atom pairs (negative energy):')
    print('-' * 60)

    # Map from flat index to (i,j) - based on how inflate tiles
    sorted_indices = np.argsort(avg_pair_energies)
    for rank, flat_idx in enumerate(sorted_indices[:10]):
        i_a = flat_idx % NA  # atom index in A
        i_b = flat_idx // NA  # atom index in B
        e = avg_pair_energies[flat_idx]
        atom_a = elem_names.get(ZA_orig[i_a], str(ZA_orig[i_a]))
        atom_b = elem_names.get(ZB_orig[i_b], str(ZB_orig[i_b]))
        print(f'  {rank+1:2d}. A[{i_a:2d}]({atom_a}) <-> B[{i_b:2d}]({atom_b}): {e:8.4f} kcal/mol')

    print('\n' + '=' * 60)
    print('Top 10 most REPULSIVE atom pairs (positive energy):')
    print('-' * 60)
    for rank, flat_idx in enumerate(sorted_indices[-10:][::-1]):
        i_a = flat_idx % NA
        i_b = flat_idx // NA
        e = avg_pair_energies[flat_idx]
        atom_a = elem_names.get(ZA_orig[i_a], str(ZA_orig[i_a]))
        atom_b = elem_names.get(ZB_orig[i_b], str(ZB_orig[i_b]))
        print(f'  {rank+1:2d}. A[{i_a:2d}]({atom_a}) <-> B[{i_b:2d}]({atom_b}): {e:8.4f} kcal/mol')

    # Show energy decomposition per pair for understanding
    print('\n' + '=' * 60)
    print('Energy contribution distribution:')
    print(f'  Min pair energy:  {np.min(avg_pair_energies):.4f} kcal/mol')
    print(f'  Max pair energy:  {np.max(avg_pair_energies):.4f} kcal/mol')
    print(f'  Mean pair energy: {np.mean(avg_pair_energies):.4f} kcal/mol')
    print(f'  Std pair energy:  {np.std(avg_pair_energies):.4f} kcal/mol')

    # Now demonstrate ALL FOUR SAPT components
    print('\n' + '=' * 60)
    print('ALL SAPT COMPONENTS - Per-Pair Analysis')
    print('=' * 60)

    components = ['Elst', 'Exch', 'Ind', 'Disp']
    component_energies = {}

    for component in components:
        # Load dataset for this component
        ZA_c, ZB_c, GA_c, GB_c, IA_c, IB_c, RAB_c, y_c = get_dataset('nma-testing', component)
        
        # Get first dimer
        za_c, zb_c = ZA_c[0], ZB_c[0]
        ga_c, gb_c = GA_c[0], GB_c[0]
        ia_c, ib_c = IA_c[0], IB_c[0]
        rab_c = RAB_c[0]
        label_c = y_c[0]

        GAi_c, GBi_c = inflate(ga_c, gb_c)

        # Load ensemble - create architecture first, then load weights
        models = []
        for i in range(1, 9):
            model = make_model(component)
            model.load_weights(f'./models/{component}_paper{i}/model.h5')
            models.append(model)

        # Predict
        all_pair = []
        for model in models:
            pair_e = model([za_c, zb_c, rab_c, GAi_c, GBi_c, ia_c, ib_c]).numpy().flatten()
            all_pair.append(pair_e)

        avg_pair = np.mean(all_pair, axis=0)
        component_energies[component] = avg_pair

        predicted = np.sum(avg_pair)
        actual = label_c
        print(f'\n{component}:')
        print(f'  Predicted: {predicted:8.4f} kcal/mol')
        print(f'  Actual:    {actual:8.4f} kcal/mol')
        print(f'  Error:     {predicted - actual:8.4f} kcal/mol')

    # Total energy
    total_predicted = sum(np.sum(component_energies[c]) for c in components)
    total_actual = sample['Total']
    print(f'\nTotal:')
    print(f'  Predicted: {total_predicted:8.4f} kcal/mol')
    print(f'  Actual:    {total_actual:8.4f} kcal/mol')
    print(f'  Error:     {total_predicted - total_actual:8.4f} kcal/mol')

    # KINSHIP Integration Demo - Mapping to interaction types
    print('\n' + '=' * 60)
    print('KINSHIP INTEGRATION CONCEPT')
    print('=' * 60)
    print('''
For each atom pair, we have four energy components:
  - Elst (electrostatic): Dominant in salt bridges, H-bonds
  - Exch (exchange/Pauli repulsion): Short-range steric effects
  - Ind (induction/polarization): Charge transfer, H-bonds
  - Disp (dispersion): Hydrophobic, pi-pi, van der Waals

Interaction type classification based on dominant component:
  - |Elst| > threshold AND opposite charges → Salt bridge
  - |Elst| + |Ind| dominant, H involved → Hydrogen bond
  - |Disp| dominant, C-C pairs → Hydrophobic
  - |Disp| dominant, aromatic rings → Pi-Pi stacking
  - Mixed contributions → van der Waals / general

This per-pair decomposition allows us to:
1. Assign interaction type based on energy components
2. Use actual energy values for continuous scoring
3. Apply thresholds for binary interaction detection
4. Aggregate atom-pair energies to residue-level interactions
''')

    print('=' * 60)
    print('Demo complete!')
    print('=' * 60)


if __name__ == '__main__':
    main()
