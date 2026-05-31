import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set global plotting style
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
sns.set(style="whitegrid", context="notebook")


def analyze_flow_deviation_distribution(csv_path: str, output_dir: str = "./results"):
    """
    Analyze the distribution of Flow_Deviation and Flow_Deviation/Flow_Lower
    and generate visualization charts.
    
    Args:
        csv_path: Path to the CSV file containing pump strategy data
        output_dir: Directory to save generated plots and result files
        
    Returns:
        dict: Contains both distribution analysis results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    
    required_cols = ['Flow_Deviation', 'Flow_Lower', 'Header_Press', 'Liquid_Level']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    df_clean = df.dropna(subset=['Flow_Deviation', 'Flow_Lower', 'Header_Press', 'Liquid_Level'])
    df_clean = df_clean[df_clean['Flow_Lower'] > 0]
    
    # ==================== 三元组数据行数统计 ====================
    triple_counts = (
        df_clean
        .groupby(['Header_Press', 'Flow_Lower', 'Liquid_Level'])
        .size()
        .reset_index(name='Row_Count')
    )
    
    triple_counts.sort_values(by='Row_Count', ascending=False, inplace=True)
    
    triple_csv_path = os.path.join(output_dir, 'header_flowlower_liquid_rowcount.csv')
    triple_counts.to_csv(triple_csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ Triple group row count saved to: {triple_csv_path}")
    # ============================================================
    
    # ==================== Analysis 1: Flow_Deviation Distribution ====================
    deviation_bins = [0, 50, 100, 150, 200, 250, 300, float('inf')]
    deviation_labels = ['<50', '50-100', '100-150', '150-200', '200-250', '250-300', '>300']
    
    df_clean['deviation_bin'] = pd.cut(
        df_clean['Flow_Deviation'].abs(), 
        bins=deviation_bins, 
        labels=deviation_labels,
        right=False
    )
    
    deviation_counts = df_clean['deviation_bin'].value_counts().sort_index()
    deviation_percentages = (deviation_counts / len(df_clean) * 100).round(2)
    
    deviation_distribution = {
        'counts': deviation_counts.to_dict(),
        'percentages': deviation_percentages.to_dict(),
        'total_samples': len(df_clean)
    }
    
    # ==================== Analysis 2: Flow_Deviation / Flow_Lower Distribution ====================
    df_clean['deviation_ratio_pct'] = (df_clean['Flow_Deviation'] / df_clean['Flow_Lower']) * 100
    
    ratio_bins = [0, 5, 10, 15, 20, 25, 30, float('inf')]
    ratio_labels = ['<5%', '5-10%', '10-15%', '15-20%', '20-25%', '25-30%', '>30%']
    
    df_clean['ratio_bin'] = pd.cut(
        df_clean['deviation_ratio_pct'].abs(),
        bins=ratio_bins,
        labels=ratio_labels,
        right=False
    )
    
    ratio_counts = df_clean['ratio_bin'].value_counts().sort_index()
    ratio_percentages = (ratio_counts / len(df_clean) * 100).round(2)
    
    ratio_distribution = {
        'counts': ratio_counts.to_dict(),
        'percentages': ratio_percentages.to_dict(),
        'total_samples': len(df_clean)
    }
    
    # ==================== Generate Visualization Charts ====================
    _generate_deviation_histogram(df_clean, output_dir)
    _generate_ratio_histogram(df_clean, output_dir)
    _generate_deviation_boxplot(df_clean, output_dir)
    _generate_ratio_boxplot(df_clean, output_dir)
    _generate_pie_charts(deviation_counts, ratio_counts, output_dir)
    _generate_bar_charts(deviation_counts, ratio_counts, output_dir)
    _generate_triple_rowcount_histogram(triple_counts, output_dir)
    
    # ==================== Output Results ====================
    print("=" * 70)
    print("FLOW DEVIATION DISTRIBUTION ANALYSIS")
    print("=" * 70)
    
    print(f"\nTotal valid samples: {len(df_clean)}")
    print("\n--- Flow_Deviation Distribution (Absolute Values) ---")
    for label in deviation_labels:
        count = deviation_distribution['counts'].get(label, 0)
        pct = deviation_distribution['percentages'].get(label, 0)
        print(f"{label:>8}: {count:>6} samples ({pct:>6.2f}%)")
    
    print("\n--- Flow_Deviation / Flow_Lower Distribution (Percentages) ---")
    for label in ratio_labels:
        count = ratio_distribution['counts'].get(label, 0)
        pct = ratio_distribution['percentages'].get(label, 0)
        print(f"{label:>8}: {count:>6} samples ({pct:>6.2f}%)")
    
    result_df = pd.DataFrame({
        'Interval': deviation_labels + ratio_labels,
        'Type': ['Absolute'] * len(deviation_labels) + ['Ratio'] * len(ratio_labels),
        'Count': [deviation_distribution['counts'].get(l, 0) for l in deviation_labels] +
                 [ratio_distribution['counts'].get(l, 0) for l in ratio_labels],
        'Percentage': [deviation_distribution['percentages'].get(l, 0) for l in deviation_labels] +
                      [ratio_distribution['percentages'].get(l, 0) for l in ratio_labels]
    })
    
    result_csv_path = os.path.join(output_dir, 'flow_deviation_distribution_results.csv')
    result_df.to_csv(result_csv_path, index=False, encoding='utf-8-sig')
    print(f"\nResults saved to: {result_csv_path}")
    
    return {
        'deviation_distribution': deviation_distribution,
        'ratio_distribution': ratio_distribution,
        'triple_counts': triple_counts
    }


def _generate_deviation_histogram(df: pd.DataFrame, output_dir: str):
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='Flow_Deviation', bins=30, kde=True, color='steelblue')
    plt.title('Distribution of Flow Deviation (Absolute Values)', fontsize=14, fontweight='bold')
    plt.xlabel('Flow Deviation', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'flow_deviation_histogram.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _generate_ratio_histogram(df: pd.DataFrame, output_dir: str):
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='deviation_ratio_pct', bins=30, kde=True, color='coral')
    plt.title('Distribution of Flow Deviation Ratio (%)', fontsize=14, fontweight='bold')
    plt.xlabel('Flow Deviation / Flow_Lower (%)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'flow_deviation_ratio_histogram.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _generate_deviation_boxplot(df: pd.DataFrame, output_dir: str):
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='deviation_bin', y='Flow_Deviation', color='skyblue')
    plt.title('Flow Deviation Distribution by Interval (Box Plot)', fontsize=14, fontweight='bold')
    plt.xlabel('Deviation Interval', fontsize=12)
    plt.ylabel('Flow Deviation', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'flow_deviation_boxplot.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _generate_ratio_boxplot(df: pd.DataFrame, output_dir: str):
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='ratio_bin', y='deviation_ratio_pct', color='lightgreen')
    plt.title('Flow Deviation Ratio Distribution by Interval (Box Plot)', fontsize=14, fontweight='bold')
    plt.xlabel('Ratio Interval', fontsize=12)
    plt.ylabel('Flow Deviation / Flow_Lower (%)', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'flow_deviation_ratio_boxplot.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _generate_pie_charts(deviation_counts: pd.Series, ratio_counts: pd.Series, output_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].pie(deviation_counts.values, labels=deviation_counts.index, autopct='%1.1f%%',
                colors=sns.color_palette("Blues", len(deviation_counts)), startangle=90)
    axes[0].set_title('Flow Deviation Distribution (Absolute)', fontsize=14, fontweight='bold')
    
    axes[1].pie(ratio_counts.values, labels=ratio_counts.index, autopct='%1.1f%%',
                colors=sns.color_palette("Oranges", len(ratio_counts)), startangle=90)
    axes[1].set_title('Flow Deviation Ratio Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'flow_deviation_pie_charts.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _generate_bar_charts(deviation_counts: pd.Series, ratio_counts: pd.Series, output_dir: str):
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    deviation_counts.plot(kind='bar', ax=axes[0], color='steelblue')
    axes[0].set_title('Flow Deviation Distribution (Absolute Values)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Deviation Interval', fontsize=12)
    axes[0].set_ylabel('Sample Count', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    
    for i, v in enumerate(deviation_counts.values):
        axes[0].text(i, v + 5, str(v), ha='center', va='bottom', fontsize=10)
    
    ratio_counts.plot(kind='bar', ax=axes[1], color='coral')
    axes[1].set_title('Flow Deviation Ratio Distribution', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Ratio Interval', fontsize=12)
    axes[1].set_ylabel('Sample Count', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    
    for i, v in enumerate(ratio_counts.values):
        axes[1].text(i, v + 5, str(v), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'flow_deviation_bar_charts.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _generate_triple_rowcount_histogram(triple_counts: pd.DataFrame, output_dir: str):
    """
    Generate histogram showing frequency of Row_Count for
    (Header_Press, Flow_Lower, Liquid_Level) triples.
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(data=triple_counts, x='Row_Count', bins=30, kde=True, color='purple')
    plt.title('Frequency Histogram of Triple Group Row Counts', fontsize=14, fontweight='bold')
    plt.xlabel('Row Count per (Header_Press, Flow_Lower, Liquid_Level)', fontsize=12)
    plt.ylabel('Frequency (Number of Triple Groups)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'triple_rowcount_histogram.png'), dpi=300, bbox_inches='tight')
    plt.close()



if __name__ == "__main__":
    csv_path = r'D:\Bishan_Project\Bishan_Project\pump_optimization_results_20260527_214453.csv'
    analyze_flow_deviation_distribution(csv_path, output_dir="./analysis_results")
