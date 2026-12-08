# /// script
# dependencies = ["marimo", "numpy", "pandas", "matplotlib", "scipy", "scikit-learn"]
# ///
import marimo
app=marimo.App()
@app.cell
def __():
 import marimo as mo
 mo.md("# Thực nghiệm 3 — Dataset mới ECG200\n\nĐọc TRAIN/TEST TSV; ghép X,y. Nhãn y chỉ dùng sau clustering để tính ARI/NMI/ACC. Chỉ số nội tại: Silhouette, Davies–Bouldin, Calinski–Harabasz. Không đưa nhãn vào thuật toán AHC.")
 return
if __name__=="__main__": app.run()
