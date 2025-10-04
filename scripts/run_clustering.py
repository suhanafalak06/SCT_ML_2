import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cluster import load_mall_data, preprocess, run_kmeans, plot_clusters, choose_k_elbow


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', '-i', help='Path to CSV file', default='data/mall_customers.csv')
    p.add_argument('--k', '-k', type=int, help='Number of clusters', default=5)
    p.add_argument('--out', '-o', help='Path to save cluster plot', default='results/clusters.png')
    p.add_argument('--kmax', type=int, help='Max K to compute elbow for', default=8)
    args = p.parse_args()

    df = load_mall_data(args.input)
    X, feats = preprocess(df)
    ks, inertias = choose_k_elbow(X, k_max=args.kmax)
    print('Elbow:', list(zip(ks, inertias)))
    km = run_kmeans(X, k=args.k)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plot_clusters(feats, km.labels_, args.k, out_path=args.out)
    print(f'Cluster plot saved to {args.out}')


if __name__ == '__main__':
    main()
