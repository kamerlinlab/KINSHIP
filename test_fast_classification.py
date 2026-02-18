#!/usr/bin/env python
"""
Test script for fast trajectory analysis and classification.

Uses stride=20 to analyze every 20th frame of CYM and CSP trajectories.
"""
import time
from kinship.contacts import ContactAnalyzer
from kinship.analysis import ClassificationAnalyzer

def main():
    print("=" * 60)
    print("KINSHIP Fast Contact Analysis Test")
    print("=" * 60)
    
    # Create analyzer with sigmoid scoring (continuous)
    analyzer = ContactAnalyzer(scoring='sigmoid')
    
    # Analyze CYM trajectory (every 20th frame)
    print("\n[1/2] Analyzing CYM trajectory (stride=20)...")
    t0 = time.time()
    cym_result = analyzer.analyze(
        'kin_kif_examples/topology_kap_cym.gro',
        'kin_kif_examples/kap_cym.xtc',
        stride=20,
        fast=True
    )
    cym_time = time.time() - t0
    print(f"CYM analysis completed in {cym_time:.1f}s")
    print(f"  Frames analyzed: {cym_result.metadata.get('frames_analyzed', 'N/A')}")
    print(f"  Contacts found: {len(cym_result.interactions)}")
    
    # Analyze CSP trajectory (every 20th frame)
    print("\n[2/2] Analyzing CSP trajectory (stride=20)...")
    t0 = time.time()
    csp_result = analyzer.analyze(
        'kin_kif_examples/topology_kap_csp.gro',
        'kin_kif_examples/kap_csp.xtc',
        stride=20,
        fast=True
    )
    csp_time = time.time() - t0
    print(f"CSP analysis completed in {csp_time:.1f}s")
    print(f"  Frames analyzed: {csp_result.metadata.get('frames_analyzed', 'N/A')}")
    print(f"  Contacts found: {len(csp_result.interactions)}")
    
    # Run classification analysis
    print("\n" + "=" * 60)
    print("Classification Analysis (CYM vs CSP)")
    print("=" * 60)
    
    classifier = ClassificationAnalyzer(
        results={'CYM': cym_result, 'CSP': csp_result},
        class_names=['CYM', 'CSP']
    )
    
    # Calculate JS distances
    print("\nCalculating Jensen-Shannon distances...")
    js_results = classifier.calc_js_distances(kde_bandwidth=0.02)
    print(f"JS distances calculated for {len(js_results)} contacts")
    
    # Calculate mutual information
    print("Calculating mutual information...")
    mi_results = classifier.calc_mutual_information()
    print(f"MI calculated for {len(mi_results)} contacts")
    
    # Get top differentiating interactions
    print("\n" + "=" * 60)
    print("TOP 10 DIFFERENTIATING INTERACTIONS (by JS distance)")
    print("=" * 60)
    top_js = classifier.get_top_interactions(method='js_distance', n=10)
    for i, (contact, score) in enumerate(top_js, 1):
        print(f"{i:2}. {contact}: {score:.4f}")
    
    print("\n" + "=" * 60)
    print("TOP 10 DIFFERENTIATING INTERACTIONS (by mutual information)")
    print("=" * 60)
    top_mi = classifier.get_top_interactions(method='mutual_info', n=10)
    for i, (contact, score) in enumerate(top_mi, 1):
        print(f"{i:2}. {contact}: {score:.4f}")
    
    # Class statistics - show stats for top interaction
    print("\n" + "=" * 60)
    print("CLASS STATISTICS FOR TOP INTERACTION")
    print("=" * 60)
    if top_js:
        top_contact = top_js[0][0]
        stats = classifier.get_class_statistics(top_contact)
        print(f"Interaction: {top_contact}")
        for class_name, class_stats in stats.items():
            print(f"  {class_name}: mean={class_stats['mean']:.3f}, std={class_stats['std']:.3f}, "
                  f"min={class_stats['min']:.3f}, max={class_stats['max']:.3f}")
    
    # Summary
    print("\n")
    classifier.summarize()
    
    print("\n" + "=" * 60)
    print(f"Total time: {cym_time + csp_time:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
