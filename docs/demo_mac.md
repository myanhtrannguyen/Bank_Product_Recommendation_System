# Demo Santander trên Mac

Website chạy tại [127.0.0.1:5173](http://127.0.0.1:5173). [Swagger API](http://127.0.0.1:8000/docs) liệt kê các điểm truy cập dữ liệu.

Demo dùng gói đã xuất trên server trong thư mục `data/SantanderProductRecommendation/demo/2016-02/`. API đọc các bảng Parquet đã tính sẵn. Mac phục vụ cả giao diện và API bằng CPU.

## Kịch bản trình bày khoảng 3 phút

1. **Mở Customer list.** Nêu bài toán của chuyên viên ngân hàng có ngân sách chăm sóc giới hạn. Chọn **Activity → Active**, bật **Priority only** và giữ **Highest risk first**. Cờ ưu tiên lấy 10% điểm rủi ro cao nhất trong toàn bộ khách active được chấm điểm tại snapshot.
2. **Mở một hồ sơ.** Bấm mã khách ở đầu danh sách. Chỉ ba đầu ra trên cùng hồ sơ. LightGBM dự báo rủi ro bất hoạt tại **05/2016**. R4 xếp hạng tối đa bảy sản phẩm đủ điều kiện cho **03/2016**. C0 với trọng số `behavior` hiển thị phân khúc. Phần **Observed history** hiển thị các tháng có dữ liệu quan sát.
3. **Mở phân khúc.** Bấm **View segment** để xem quy mô cụm tháng 02, hồ sơ cụm từ snapshot fit và các chuyển cụm quan sát được. Bấm **View customers in this cluster** để trở lại danh sách của cụm đó.
4. **Nhập và xuất CSV.** Trong **Customer list**, chọn **Import customer IDs**, mở tệp `data/SantanderProductRecommendation/demo/demo-customer-ids.csv` rồi bấm **Use matching IDs**. Chọn một hoặc hai dòng, giữ **Both tables (ZIP)** và bấm **Export selected**. Trong ZIP, `customer_summary.csv` chứa hồ sơ, điểm rủi ro và cụm. `recommendations.csv` chứa danh sách sản phẩm, thứ hạng và tháng mục tiêu.
5. **Mở Model results.** Gói tháng 02 chọn NN Addition `(256,128)` tại **epoch 9**, trọng số LightGBM **0.2** và validation **MAP@7 = 0.026819**. Mục *Recommendation benchmark* ghi test **04→05/2016**, với **MAP@7 = 0.026590** và **Recall@3 = 91.90%**. Nêu rõ lịch đánh giá khi trình bày từng con số.

## Mở lại sau khi dừng

Nếu phiên demo chạy nền vẫn đang mở, dùng các lệnh sau để dừng phiên đó.

```bash
launchctl remove local.santander-demo.ui
launchctl remove local.santander-demo.api
```

Chạy hai lệnh sau trong hai terminal, từ thư mục gốc repo. Giữ các terminal mở khi trình bày và dùng `Ctrl+C` để dừng.

**Terminal 1**

```bash
data/SantanderProductRecommendation/demo/.mac-runtime/api-venv/bin/python \
  -m uvicorn src.demo.api:app --host 127.0.0.1 --port 8000
```

**Terminal 2**

```bash
NITRO_HOST=127.0.0.1 NITRO_PORT=5173 node src/ui/.output/server/index.mjs
```

Khi cần tạo lại môi trường hoặc build giao diện, chạy các lệnh sau từ thư mục gốc. Cần Python 3.13, Node.js và Bun.

```bash
RUNTIME=data/SantanderProductRecommendation/demo/.mac-runtime
python3.13 -m venv "$RUNTIME/api-venv"
"$RUNTIME/api-venv/bin/python" -m pip install -r requirements-demo.txt

cd src/ui
bun install --frozen-lockfile
NITRO_PRESET=node-server VITE_DEMO_API_URL=http://127.0.0.1:8000/api/v1 bun run build
```
