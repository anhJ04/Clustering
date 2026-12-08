# /// script
# dependencies = ["marimo", "numpy", "pandas", "matplotlib", "scipy"]
# ///
import marimo
app=marimo.App()
@app.cell
def __():
 import marimo as mo
 mo.md("# Thực nghiệm 2 — Ablation chuẩn hóa\n\nSo sánh cùng dữ liệu, metric, linkage và k trong hai điều kiện: không chuẩn hóa và z-normalization từng chuỗi. Chỉ thay đổi bước chuẩn hóa. Báo cáo metric chất lượng và runtime.")
 return
if __name__=="__main__": app.run()
