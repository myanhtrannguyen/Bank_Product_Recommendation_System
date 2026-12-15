**Will They Stay, and What Comes Next?**

**Kế hoạch coding NN, ensemble GBM + NN và phân cụm có graph**

**1. Phạm vi và quyết định triển khai**

Santander là nguồn dữ liệu duy nhất. Đặc trưng được tính từ hồ sơ, sản phẩm và lịch sử đã quan sát đến tháng dự báo. Dùng pipeline preprocess hiện có và tái sử dụng bộ tạo feature, nhãn, mask và metric của baseline.

Lộ trình gồm NN presence → NN addition → ensemble → K-means → graph cố định → phân cụm học cùng graph → kết nối quyết định chăm sóc. NN và K-means có thể được triển khai độc lập trong khi baseline đang chạy.

Giải pháp Kaggle trong cuộc trao đổi dùng 12 NN, 8 GBM và nhiều đặc trưng lịch sử. Kế hoạch này bắt đầu bằng hai NN và ensemble nhỏ để đo lợi ích từng thành phần. Đầu ra ban đầu gồm 24 sản phẩm, giữ thứ tự bằng product_order.json. Các đầu ra hiếm được báo cáo riêng. Đây là các lựa chọn triển khai của project. Chưa có kết quả thực nghiệm cho NN, ensemble hay graph.

Đối với phân cụm, đề xuất tiến từ K-means đến graph attention trên các nhóm nhỏ đại diện. Hướng học embedding và phân cụm đồng thời tham khảo DEC và DAEGC. Cấu hình graph trên nhóm nhỏ trong tài liệu là phương án thích nghi cho quy mô Santander.

**2. Hợp đồng dữ liệu dùng chung**

| Thành phần | Hợp đồng |
|---|---|
| Khóa | customer_id ánh xạ từ ncodpers, as_of_month, target_month |
| Đặc trưng | x_numeric float32, x_categorical int64, lịch sử và các cờ thiếu. Lưu feature_order, category vocabulary, training cutoff, phiên bản preprocess |
| Trạng thái hiện tại | owned_now[N,24], owned_known[N,24] |
| Nhãn presence | owned_next[N,24], next_known[N,24] tại đúng tháng t+1 |
| Nhãn addition | positive khi owned_now=0 và owned_next=1, chỉ xét cặp có trạng thái hợp lệ và hiện chưa sở hữu |
| Mask loss presence | next_known |
| Mask loss addition | owned_known AND owned_now=0 AND next_known |
| Mask ứng viên | owned_known AND owned_now=0. Dùng thông tin hiện tại khi suy luận |
| Dự báo | Mỗi dòng có customer_id, as_of_month, product_id, score và model_version |
| Mask đánh giá | Tách khỏi mask ứng viên. Chỉ dùng khi tính metric có nhãn |

Giữ mọi khách không bổ sung sản phẩm làm mẫu huấn luyện hợp lệ. Với NN presence, những sản phẩm đang sở hữu vẫn có thể đóng góp loss nếu nhãn tháng sau đã biết. Với NN addition, mỗi đầu ra chỉ nhận loss từ khách đủ điều kiện chưa sở hữu sản phẩm đó.

Nhãn thiếu được thay tạm bằng giá trị hữu hạn trước khi gọi loss, rồi áp dụng mask. Nhân NaN với 0 vẫn tạo NaN, nên phải thay trước phép tính. Batch có tổng mask bằng 0 được bỏ qua trong bước tối ưu.

Khóa dự báo của các mô hình phải khớp chính xác trước khi ensemble. Sau outer join, dừng ở kiểm tra nếu có thiếu hoặc trùng khóa ngoài các fallback đã định nghĩa. Product order được đọc từ một artifact dùng chung.

Bộ feature hiện có được mở rộng với lag 1/2/3/6 tháng, số lần thêm/bỏ trong 1/3/6 tháng và thời gian duy trì sản phẩm. Cửa sổ thiếu lịch sử có mask và số tháng thực sự quan sát. Chuyển trạng thái hoạt động chỉ tính trên những bước đã bắt đầu biến động từ 07→08/2015.

**3. Lịch thực nghiệm và quy tắc thời gian**

| Run | Train — tháng đầu vào | Validation — tháng đầu vào | Test — tháng đầu vào |
|---|---|---|---|
| Recommendation benchmark | 01–12/2015, nhãn 02/2015–01/2016 | 01–03/2016, nhãn 02–04/2016 | 04/2016, nhãn 05/2016 |
| Bất hoạt | 07–08/2015, nhãn 10–11/2015 | 11/2015, nhãn 02/2016 | 02/2016, nhãn 05/2016 |

Trong recommendation benchmark, mô hình thành phần và preprocessing được fit bằng train. Chọn epoch, trọng số và các tham số trên validation rồi đánh giá test. Được dùng lịch sử đầu vào đã quan sát của các tháng validation trước khi dự báo tháng sau. Nhãn test giữ riêng.

Một lịch triển khai riêng phục vụ demo thống nhất tại 02/2016 được định nghĩa như sau.

| Thành phần | Mốc có thể dùng trước khi chốt mô hình |
|---|---|
| Recommendation train | Đầu vào 01–10/2015, nhãn đến 11/2015 |
| Recommendation validation | Đầu vào 11–12/2015, nhãn đến 01/2016 |
| Recommendation test | Đầu vào 02/2016, nhãn 03/2016 |
| Clustering train | Một snapshot/khách tại 10/2015, dùng lịch sử đến tháng này |
| Clustering validation | Snapshot 11–12/2015, gán bằng mô hình đã fit |
| Clustering test | Snapshot 02/2016 |
| Churn | Giữ lịch bất hoạt trong bảng trên. Chốt bằng snapshot 02/2016 rồi dự báo 05/2016 |

Với khách chưa có mặt ở snapshot fit clustering, dùng phép gán cụm cho khách mới từ mô hình đã fit. Tên và profile cụm lấy từ training cohort. Tập phân cụm bao gồm khách active và inactive có dữ liệu hợp lệ. Churn scorer chỉ áp dụng cho khách đủ điều kiện active.

Để đánh giá cluster-assisted recommendation trên nhiều mốc train, sử dụng expanding-window temporal out-of-fold. Encoder, graph, centroid và thống kê sản phẩm của một fold chỉ được fit từ lịch sử được phép trước mốc dự báo fold đó. Các fold chưa đủ lịch sử dùng prior phổ biến từ lịch sử sẵn có. Mỗi dòng score ghi rõ cutoff của nguồn. Cách này đặc biệt cần thiết khi sinh thống kê cụm có sử dụng nhãn sản phẩm tương lai.

**4. NN presence — mô hình triển khai đầu tiên**

Mục tiêu học là trạng thái sở hữu ở tháng t+1, cùng hướng NN trong lời giải Kaggle người dùng cung cấp.

| Khối | Cấu hình khởi đầu |
|---|---|
| Numeric | float32, điền và chuẩn hóa bằng train, kèm missing flags |
| Categorical | Embedding riêng mỗi cột, index dành cho MISSING và UNSEEN. Dim=min(32,max(4,ceil(sqrt(cardinality)))) |
| Input | Ghép numeric, lịch sử, mask và embedding categorical |
| Hidden 1 | Linear → 512 → ReLU → Dropout(0.2) |
| Hidden 2 | Linear → 512 → ReLU → Dropout(0.2) |
| Output | Linear → 24 logits |
| Loss | BCEWithLogitsLoss(reduction="none"), áp dụng mask |
| Inference | sigmoid(logits), lọc ứng viên, xếp Top-7 |

Công thức loss là L = sum(mask * BCE(logit,target_safe)) / sum(mask). Công thức giữ mọi nhãn đã biết và tránh thay nhãn thiếu thành âm.

Dùng AdamW với learning_rate=1e-3, weight_decay=1e-4. Chạy thử batch_size=1024, epochs=20, patience=3 theo MAP@7 validation. Giảm batch nếu thiếu VRAM. Các giá trị này là điểm khởi đầu, ghi vào config để chạy lại được.

Train seed 42 trước. Sau khi entry point và metric ổn định, chạy thêm 2026 và 3407. Nếu dùng ensemble nhiều seed, trung bình score sigmoid từng seed trước khi blend với GBM.

Checkpoint lưu model_state_dict, feature schema, category vocabulary, product order, normalization stats, optimizer state để resume, seed, cutoff và metric chọn epoch. BatchNorm được bỏ ở bản đầu để giảm phụ thuộc kích thước batch.

pos_weight mặc định là 1. Thử trọng số lớp trong một ablation riêng, ghi metric từng sản phẩm. Phải kiểm tra thang score khi blend, vì thay trọng số lớp có thể thay đổi ý nghĩa xác suất.

Điều kiện hoàn thành gồm loss hữu hạn, loss giảm trên một mẫu nhỏ cố định, mask được áp dụng đúng, suy luận batch không làm đổi kết quả xếp hạng và dự báo không có sản phẩm đã sở hữu trong Top-7.

**5. NN addition — mô hình so sánh thứ hai**

Dùng cùng input, backbone và 24 output với NN presence. Đổi target và mask sang addition. Chỉ khách chưa sở hữu từng sản phẩm và có nhãn tương lai hợp lệ được tính loss cho đầu ra đó.

Khách bổ sung nhiều sản phẩm được biểu diễn bằng vector nhiều nhãn dương. Khách không bổ sung vẫn cung cấp các nhãn âm hợp lệ. Đầu ra score có ý nghĩa điều kiện trên việc chưa sở hữu sản phẩm.

So sánh presence và addition trên đúng cùng cohort, candidate mask và product order. Sản phẩm không có mẫu dương train cần được gắn cờ unlearnable_in_train, báo cáo support và fallback đã thống nhất. Fallback cho mọi mô hình phải dùng lịch sử train và được lưu cùng artifact. Bản đầu dùng prior đã làm trơn từ số cặp eligible trong train, tham số làm trơn được chốt trước hoặc chọn trên validation.

Giữ 24 output ban đầu. Nếu khảo sát phiên bản 16 sản phẩm phổ biến, chọn danh sách từ train rồi dùng cùng fallback cho tám sản phẩm còn lại ở mọi baseline so sánh.

**6. Ensemble GBM + NN**

Tái sử dụng scores từ các baseline GBM đã chạy. Với product p, GBM addition được train trên khách chưa sở hữu p tại t và có nhãn tại t+1.

Cấu hình thí nghiệm lần lượt gồm GBM; NN presence; NN addition; GBM+presence; GBM+addition. Sau khi xác định hai thành phần bổ sung tốt cho nhau mới thử ensemble ba thành phần hoặc nhiều seed.

Bước đầu dùng một alpha cho mọi sản phẩm.

score_ensemble = alpha * score_gbm + (1-alpha) * score_nn

Quét alpha từ 0 đến 1 với bước 0.1 trên validation. Đánh giá từng tháng và MAP@7 pooled với trọng số theo số khách. Điểm blend là ranking score vì presence và addition học hai mục tiêu khác nhau. Trong dashboard hiển thị mức ưu tiên sản phẩm, tách khỏi xác suất churn đã kiểm tra calibration.

Sau khi blend, áp dụng candidate mask bằng -infinity cho phần tử không đủ điều kiện, lọc ra trước khi lấy Top-7. Nếu số ứng viên dưới 7 thì trả danh sách ngắn hơn. Stable tie-break bằng product order đã khóa. Candidate rỗng trả danh sách rỗng và reason code.

Nếu blend score chưa ổn định do khác thang điểm, thử rank blend như ablation. Không đồng thời thêm calibration, product-specific alpha và month overrides trong cùng lần so sánh.

Trọng số theo sản phẩm chỉ triển khai sau khi có bằng chứng từ alpha toàn cục. Cần số ca dương validation đủ cho từng sản phẩm và có regularization về alpha toàn cục. Chọn mọi trọng số bằng validation theo thời gian.

Bảng metrics chứa model_id, validation_month, MAP@7, Recall@3 trên khách có bổ sung, số khách đủ nhãn, số khách có bổ sung và recall theo sản phẩm. Main MAP@7 giữ khách không bổ sung với AP=0. Primary cohort có đủ 24 trạng thái tại t và t+1, đồng thời báo cáo tỷ lệ loại. Các metric sản phẩm riêng sử dụng mask hợp lệ của từng sản phẩm.

**7. Phân khúc có thể giải thích — dữ liệu và baseline**

Bộ segmentation_features có ba nhóm chính.

| Nhóm | Ví dụ | Trọng số khởi đầu trong khoảng cách |
|---|---|---|
| Danh mục sản phẩm | 24 ownership và các nhóm sản phẩm đã có mapping | 0.5 |
| Lịch sử danh mục | additions/removals 3 tháng, persistence và lịch sử đủ quan sát | 0.3 |
| Hồ sơ và trạng thái | Thâm niên, log1p income, tuổi và trạng thái hoạt động tại cutoff | 0.2 |

Chuẩn hóa numeric bằng train. Nhân mỗi block với sqrt(weight / number_of_encoded_dimensions) để giới hạn ảnh hưởng do số cột. Categorical trong reconstruction có loss theo field, tránh một cột cardinality cao chi phối toàn bộ loss. Những trọng số trên là giả định khởi đầu. Chạy ablation weight đều và weight ưu tiên hành vi.

Mask thiếu phục vụ kiểm tra chất lượng cụm, trọng số thấp trong khoảng cách. Kiểm tra phân bố missingness trong từng cụm. ID, nhãn tương lai, churn score và recommendation score không tham gia học phân khúc bản đầu.

C0 dùng MiniBatchKMeans với K trong {3,4,5,6}, nhiều seed, n_init được đặt tường minh. Fit trên một snapshot/khách tại cutoff. API cần fit, predict, transform và export_profile. Profile cụm báo cáo size, median/IQR numeric, tỷ lệ sản phẩm, mức thay đổi lịch sử, cờ thiếu và các đặc trưng khác biệt với toàn cohort.

Tên cụm được đặt sau khi đọc profile trên thang đo gốc. Churn rate tương lai chỉ là thống kê đánh giá hậu kiểm, có cutoff ghi rõ.

C1 dùng autoencoder + K-means. Encoder D→128→32, decoder 32→128→D. So sánh representation 32 chiều với features gốc trước khi thêm graph. Tách phần đóng góp của học representation khỏi phần đóng góp của graph.

Có thể dùng Gaussian Mixture như mô hình kiểm tra soft assignment trong latent 32 chiều, trên tập pilot. Hướng học trọng số graph chính được triển khai ở phần tiếp theo.

**8. Hai loại trọng số giữa các cụm**

| Loại | Ý nghĩa | Cách xác định |
|---|---|---|
| W_similarity[a,b] | Hai cụm gần nhau về cấu trúc sản phẩm và hành vi | Từ affinity hoặc attention của graph đã học |
| T_transition[a,b] | Khách thuộc cụm a được quan sát chuyển sang b ở tháng tiếp theo | Đếm cùng khách ở hai tháng liên tiếp, rồi chuẩn hóa theo hàng |

W_similarity có thể đối xứng. T_transition có hướng, giữ cả phần tử ở lại cùng cụm và có thể thay đổi theo tháng. Khi hiển thị, cả hai cần legend và mốc dữ liệu riêng.

Chỉ dùng cùng một mô hình phân cụm đã đóng băng để gán cả hai tháng khi đo T_transition. Với refit khác, phải căn chỉnh cluster IDs hoặc gắn version riêng trước khi so sánh.

Tất cả transition dùng cho huấn luyện và chọn cấu hình phải có tháng đích đã quan sát tại cutoff. T_transition tương lai có thể dùng cho đánh giá mô tả khi nó được giữ ngoài quá trình fit.

Đặc biệt, cạnh tương đồng giữa hai cụm biểu diễn cấu trúc trong feature space đã chọn. Diễn giải nhân quả hoặc xác suất chuyển cụm cần bằng chứng bổ sung.

**9. Graph cố định sau K-means — đối chứng C2**

Với mỗi cụm a, tạo profile vector v_a trong cùng không gian đã chuẩn hóa. Tính độ tương đồng bằng Gaussian kernel exp(-distance_squared/(2*sigma_squared)). sigma được xác định từ khoảng cách train, bỏ self-loop khi xuất cạnh giữa các cụm. Khi dùng để chia sẻ thống kê, chuẩn hóa hàng thành ma trận G.

Xuất profile, graph edges và graph visualization. K-means assignments giữ theo mô hình C0 trong đối chứng này. Qua đó đo được giá trị của chia sẻ thông tin qua graph ngay khi chưa học graph attention.

Để graph có tác dụng tới recommendation, xây bảng thống kê thêm sản phẩm theo cụm từ các cặp train đã đủ nhãn.

rate[a,p] = (acquisitions[a,p] + beta*global_rate[p]) / (eligible_pairs[a,p] + beta)

beta dùng các giá trị thử {20,100,500}; chọn trên validation. eligible_pairs là khách trong cụm tại tháng đầu vào, chưa sở hữu p và có nhãn hợp lệ tháng kế tiếp. Với rate soft, thay đếm bằng trọng số soft assignment.

graph_rate = (1-rho)*rate + rho*G@rate

rho thử {0,0.1,0.3}. Dùng normalize theo hàng, xử lý hàng rỗng thành identity. Cụm nhỏ được chia sẻ thống kê từ cụm gần thay vì cho một rate cực đoan từ ít mẫu.

Kết hợp graph_rate với recommender bằng một lambda toàn cục được chọn trên validation. Lambda=0 là đối chứng. Rate và score NN/GBM khác thang đo có thể dùng rank blend trong thử nghiệm riêng. Mọi thống kê rate phải được sinh đúng temporal fold nếu trở thành feature cho mô hình khác.

**10. Hướng cải thiện chính — graph attention + deep clustering trên nhóm nhỏ**

DAEGC là tài liệu tham khảo cho học graph embedding và soft cluster assignment đồng thời. Santander thiếu graph khách hàng được quan sát trực tiếp, nên ta dựng graph từ độ tương đồng và kiểm tra chất lượng của giả định đó.

Đề xuất quy mô khởi đầu gồm M=256 nhóm nhỏ đại diện và K=4 phân khúc nghiệp vụ. M là số node graph, K là số phân khúc cuối. Thử M trong {128,256,512} sau khi pipeline chạy ổn. Độ nén này làm mất một phần khác biệt trong nhóm nhỏ, cần đo độ nhạy theo M.

Quy trình coding gồm các bước sau.

1. Fit autoencoder segmentation trên training cohort để có z_i 32 chiều. Dùng encoder riêng với recommendation NN để phân khúc không phụ thuộc trực tiếp vào nhãn sản phẩm tương lai.
2. Dùng MiniBatchKMeans trong z-space để tạo M nhóm nhỏ. Lưu centroid c_m, số khách n_m, mean features gốc và mask quan sát của từng field.
3. Dựng kNN graph giữa các centroid, k=8. Symmetrize bằng union. Edge weight ban đầu w_uv=exp(-distance_squared/(2*sigma_squared)); sigma từ train. Thử k=16 sau khi có đối chứng.
4. Dùng hai lớp GAT. Lớp 1 có 4 heads × 16 channels, lớp 2 có output 32 chiều. Truyền edge weight ban đầu qua edge_attr với edge_dim=1. Xuất attention ở lớp cuối bằng return_attention_weights=True.
5. Khởi tạo K macro-centroids bằng weighted K-means trên node embedding H, trọng số n_m.
6. Tính q_ma bằng Student-t kernel từ H_m và macro-centroid mu_a, chuẩn hóa theo hàng.
7. Học lại GAT, decoder và macro-centroids bằng reconstruction loss và clustering loss. Cập nhật target P định kỳ, detach target trước KL.
8. Đóng băng mô hình và xuất H, Q, graph attention, centroids và profile trên feature gốc.

Loss khởi đầu là L_graph = L_feature_reconstruction + 0.1*L_edge_reconstruction + 0.1*KL(P||Q).

- Feature reconstruction dùng masked BCE cho binary, MSE cho numeric đã chuẩn hóa và cross-entropy theo categorical field nếu dùng. Trung bình theo block trước khi cộng.
- Edge reconstruction dùng binary support của graph kNN làm target, inner-product decoder từ H và negative sampling trên cặp không cạnh. Mục tiêu này đo việc giữ cấu trúc graph do nhóm dựng.
- KL dùng Student-t soft assignments. f_a=sum_m(n_m*q_ma), p_ma tỷ lệ với q_ma^2/(f_a+epsilon), rồi chuẩn hóa theo hàng.
- Các loss theo node được trọng số bằng n_m/sum(n) để nhóm nhỏ ít khách không chi phối bằng nhóm lớn.
- GAT encoder và clustering head học đồng thời. Trọng số giữa phân khúc cuối được tổng hợp từ attention đã học và Q.

Pretrain feature/edge reconstruction, sau đó thêm KL. Điểm khởi đầu 100 epochs cho graph nhỏ, cập nhật P mỗi 5 epochs, Adam learning_rate=1e-3. Theo dõi loss từng phần, cluster sizes và số cụm có khách.

Để kiểm tra riêng tác động của attention, giữ graph, input, K, seed và loss như nhau rồi so sánh fixed normalized edges với learnable attention. Với mọi biến thể, export embedding và assignments trên cùng evaluation cohort.

Đầu tiên giữ customer encoder và việc chia nhóm nhỏ cố định khi tối ưu GAT+centroids. Đây là quy trình hai giai đoạn có học chung phần graph và phân cụm. Nếu sau này fine-tune customer encoder, phải dựng lại centroids/graph và kiểm tra lại toàn bộ inference mapping.

**11. Suy luận cho khách mới và tổng hợp graph giữa phân khúc**

Bản đầu gán khách vào nhóm nhỏ gần nhất bằng encoder và centroid đã đóng băng. Xác suất phân cụm của khách bằng Q của nhóm đó. Đây là phép gán có định nghĩa rõ cho khách ngoài train.

Bản cải thiện dùng top-r=3 nhóm nhỏ, trọng số a_im tỷ lệ exp(-distance(z_i,c_m)^2/tau). Tính q_ia=sum_m(a_im*Q_ma), rồi argmax để lấy cluster_id. Cách nội suy này cũng được dùng thống nhất để gán train khi tạo profile cuối và khi lập thống kê recommendation. Tau được fit/chọn bằng training/validation, lưu artifact.

Kiểm tra khoảng cách đến centroid và reconstruction error. Khách xa phân phối train được gắn assignment_confidence thấp, dùng fallback phù hợp khi chuyển sang bước chăm sóc. Gán cụm cho khách thiếu quá nhiều field cần có cờ chất lượng riêng.

Attention ở các head được lấy khi model.eval(), trung bình theo head, bỏ self-loop khi xuất graph rồi symmetrize để tạo A_learned. Cần giữ edge_index thực sự trả về từ GAT vì self-loops có thể được thêm trong layer.

Trọng số macro giữa cụm a và b được tính bằng weighted block density.

S_ab = sum_uv(n_u*n_v*A_learned_uv*Q_ua*Q_vb)

mass_a = sum_u(n_u*Q_ua)

W_raw_ab = S_ab / (mass_a*mass_b + epsilon)

Khi hiển thị, đặt diagonal về 0 và chuẩn hóa các trọng số ngoài diagonal theo giá trị lớn nhất. Khi dùng để chia sẻ rate, chuẩn hóa từng hàng và thêm residual self-weight. Lưu W_raw cùng W_display để người xem hiểu scale.

W là kết quả tổng hợp của attention và soft cluster assignments đã học. Với khách suy luận bằng nội suy top-r, profile nghiệp vụ và thống kê sản phẩm được tính lại từ q_ia thực tế. Ghi rõ W là xấp xỉ dựa trên graph nhóm đại diện.

Vì graph có M node, adjacency M×M nhỏ có thể được materialize trong chẩn đoán. Graph trên gần một triệu khách được biểu diễn qua nhóm đại diện, giữ inference theo batch.

**12. Đánh giá phân cụm và giá trị của graph**

| Mặt đánh giá | Cách làm |
|---|---|
| Độ tách cụm | Silhouette, Davies–Bouldin trên cùng feature space gốc đã chuẩn hóa và cùng mẫu khách cố định |
| Latent geometry | Báo cáo riêng silhouette trong embedding của từng mô hình |
| Độ ổn định seed | ARI giữa assignments của cùng khách qua ba seed |
| Kích thước | Số khách từng cụm, cụm rỗng, cụm cực nhỏ, missingness theo cụm |
| Khả năng diễn giải | Profile trên thang đo gốc và đặc trưng nổi bật của từng cụm |
| Ổn định graph | Tương quan W và top edges sau khi căn chỉnh cluster IDs giữa các seed |
| Chuyển nhóm theo thời gian | T_transition từ cùng khách ở hai tháng, cùng cluster version |
| Giá trị downstream | MAP@7/Recall@3 của recommender khi thêm cluster rate, rồi graph-smoothed rate |
| Chi phí | Runtime fit/inference, RAM/VRAM peak, dung lượng artifact |

Silhouette được tính trên một mẫu cố định ví dụ 10.000 khách để kiểm soát chi phí. ARI giữ nguyên tập ID. Khi so graph khác seed, căn chỉnh cụm theo overlap hoặc matching centroid trước khi so W.

Churn rate khác nhau giữa các cụm là hậu kiểm mô tả. Việc chọn mô hình phân cụm dựa vào cấu trúc và độ ổn định cần được báo cáo riêng với việc chọn mô hình tối ưu recommendation.

Nếu dùng silhouette để chốt epoch hoặc K, gọi đó là selection criterion. Nếu dùng MAP@7 validation để chốt graph/lambda, gọi đó là downstream selection. Mỗi bảng kết quả ghi rõ tiêu chí nào đã được dùng.

Không có nhãn cụm thật trong Santander. Chỉ số nội tại, ổn định và downstream cung cấp các mặt bằng chứng bổ sung. NN và graph có thể tăng độ phức tạp mà chưa tăng metric. Quyết định giữ mô hình dựa trên kết quả và chi phí.

**13. Ma trận thí nghiệm thực hiện tuần tự**

| ID | Thử nghiệm | Câu hỏi |
|---|---|---|
| R0 | Popularity | Mốc ranking phổ biến |
| R1 | GBM baseline | Cá nhân hóa cải thiện bao nhiêu |
| R2 | NN presence | Presence objective có bổ sung tín hiệu |
| R3 | NN addition | Addition objective khác presence ra sao |
| R4 | GBM + NN tốt nhất | Ensemble có tăng MAP@7 |
| C0 | K-means feature gốc | Cụm đơn giản có thể giải thích |
| C1 | Autoencoder + K-means | Học representation có ích |
| C2 | C0 + fixed graph rate | Graph giữa cụm cải thiện chia sẻ thống kê |
| C3 | Nhóm nhỏ + fixed graph encoder + clustering | Hiệu quả của pooling và graph propagation |
| C4 | Nhóm nhỏ + GAT + clustering | Attention học được có cải thiện so C3 |
| J0 | R4 + cluster rate của C0 | Đo lợi ích của phân khúc |
| J1 | R4 + graph-smoothed rate cố định C2 | Đo lợi ích của graph khi giữ phân cụm |
| J2 | R4 + cluster rate của C4, rho=0 | Đo assignment mới |
| J3 | R4 + graph-smoothed rate của C4 | Đo thêm lợi ích của liên kết giữa cụm |

Chạy một seed để xác nhận pipeline rồi ba seed cho cấu hình vào vòng so sánh cuối. Giữ số mô hình được thử hợp lý với tài nguyên. So sánh paired per-customer AP@7 và bootstrap theo khách; nếu pooled nhiều tháng thì resample theo khách để giữ liên hệ thời gian.

J0–J3 cần temporal out-of-fold scores/rates cho các mẫu huấn luyện có dùng nhãn. Baseline R4 được giữ cố định khi so sánh các biến thể graph, chỉ tune lambda và rho trên validation.

**14. Tích hợp quyết định chăm sóc**

Output customer_decisions.parquet có customer_id, as_of_month, observed_activity, churn_score, risk_rank, cluster_id, cluster_confidence, top_products, score_type, reasons, action_code và các model_version.

Risk scorer chạy trên khách active đủ dữ liệu. Khách inactive tại t được chuyển nhánh tái kích hoạt, churn_score có thể null và có reason code. Recommendation lọc owned/unknown-owned, chạy cùng lịch dữ liệu đã biết tại cutoff.

Các action_code ban đầu là quy tắc nghiệp vụ có thể review, ví dụ PRIORITY_CONTACT, NEEDS_REVIEW, PRODUCT_DISCOVERY và REACTIVATION_REVIEW. Chốt ngưỡng ưu tiên bằng validation và nguồn lực chăm sóc giả định. Hiển thị nguyên nhân từ đặc trưng quan sát hoặc model attribution, có ngày dữ liệu.

Điểm churn đã calibration và ranking score sản phẩm có nhãn hiển thị khác nhau. Trọng số graph biểu diễn affinity theo mô hình. Hiệu quả giữ chân của hành động cần dữ liệu can thiệp và đối chứng để đo.

Demo có ba phần mở rộng từ kế hoạch trước. Trong hồ sơ khách hiển thị soft membership. Trong màn hình phân khúc hiển thị graph W_similarity và bảng profile. Trong màn hình lịch sử hiển thị T_transition với tháng quan sát rõ ràng.

**15. Tổ chức code đề xuất**

Đặt các file vào repo Bank_Product_Recommendation_System hiện có. Đây là cấu trúc dự kiến vì chưa đọc source repo trên máy người dùng. Khi coding, map các vai trò vào module đã có trước khi thêm file.

| File hoặc nhóm | Trách nhiệm |
|---|---|
| src/recommendation/nn.py | PresenceMLP, AdditionMLP, feature encoder |
| src/recommendation/train_nn.py | Dataset streaming, mask loss, train/validate, checkpoint |
| src/recommendation/ensemble.py | Join predictions, blend, candidate filter, top-k |
| src/segmentation/kmeans.py | K-means baseline, profile export |
| src/segmentation/autoencoder.py | Encoder và reconstruction loss |
| src/segmentation/graph.py | Nhóm nhỏ, kNN edges, edge attributes |
| src/segmentation/train_graph.py | GAT, soft clustering, loss, checkpoints |
| src/segmentation/inference.py | Gán khách mới, confidence, versioning |
| src/segmentation/relations.py | W_similarity, T_transition, smoothing |
| src/decision/build_decisions.py | Kết hợp churn, phân khúc và recommendation |
| configs/recommendation_nn.yaml | Feature lists, product order, loss, seeds, cutoffs |
| configs/segmentation_graph.yaml | Block weights, M, K, kNN, graph losses |
| artifacts/<run_id>/ | Schema, models, prediction keys, metrics, profile, edges và provenance |

Chỉ thêm một lớp model dùng chung khi presence và addition có cùng kiến trúc, khác target_mode. Reuse baseline metric implementation để tránh sai khác MAP@7.

Các entry point cần hỗ trợ train, predict, evaluate và resume theo config. Ghi config resolved, package versions và data fingerprint cho mỗi run. Lưu checkpoint tạm rồi rename sau khi ghi hoàn tất để resume có trạng thái nhất quán.

**16. Kiểm tra cần có khi coding**

| Kiểm tra | Lỗi cần bắt |
|---|---|
| Đổi dữ liệu tháng tương lai | Feature tại t và graph của cutoff t phải giữ cùng kết quả |
| Missing target + mask | Loss hữu hạn, gradient của target chưa biết bằng 0 |
| Không có bổ sung | MAP@7 của khách bằng 0, khách vẫn được giữ |
| Nhiều bổ sung | Kiểm tra AP@7 bằng ví dụ tính tay |
| Owned/candidate | Top-k luôn lọc sản phẩm đã sở hữu và sản phẩm current status chưa biết |
| Prediction join | Phát hiện lệch product order, duplicate/missing keys |
| Temporal fit | Mọi preprocessing/graph/cluster/rate artifact có cutoff phù hợp |
| Graph edge alignment | Attention khớp edge_index trả về, self-loop xử lý đúng |
| Cluster inference | Soft assignments hữu hạn và tổng mỗi hàng bằng 1 |
| Transition | Chỉ ghép cùng khách ở đúng tháng liên tiếp |
| Reproducibility | Cùng seed và config cho kết quả trong sai số phù hợp backend |

Đây là các kiểm tra có mục tiêu cho leakage, mask và alignment, dùng dữ liệu nhỏ tổng hợp để chạy nhanh. Kết quả thực nghiệm chính vẫn chạy trên dữ liệu Santander được chia theo lịch đã chốt.

**17. Thứ tự triển khai và đầu ra**

| Chặng | Công việc | Đầu ra có thể review |
|---|---|---|
| A | Chuẩn hóa prediction contract, metric và mask từ baseline | Một schema chung và smoke checks |
| B | NN presence rồi NN addition | Checkpoint, validation scores, bảng so sánh |
| C | Ensemble alpha toàn cục | blend config và metric theo tháng |
| D | K-means, profile, graph cố định | Cluster cards, W ban đầu, transition có cutoff |
| E | Autoencoder, graph nhóm nhỏ, GAT joint clustering | Ablation C1–C4, attention và inference artifact |
| F | Cluster-assisted recommendation | J0–J3 và phân tích graph có ích ở đâu |
| G | Kết nối churn và demo | customer decisions, màn hình graph và báo cáo giới hạn |

GPU hữu ích cho NN và autoencoder. Graph vài trăm node có thể chạy CPU hoặc GPU, đo runtime thực tế trước khi tăng M. Chạy phân khúc trên một snapshot/khách, suy luận theo batch và lưu dạng Parquet. Chi phí feature matrix của NN thường cần được đo riêng với VRAM model.

Có thể chuẩn bị Chặng A, B và D trong lúc baseline chạy. Trọng số ensemble phụ thuộc các score baseline cùng cohort. Việc chốt mô hình để kết nối demo diễn ra sau khi có bảng so sánh.

**18. Nguồn tham khảo và phạm vi áp dụng**

- Lời giải Kaggle #1 do người dùng cung cấp là cơ sở cho NN presence, ensemble GBM+NN và feature lịch sử. Bài gốc được tìm thấy nhưng công cụ đọc web chưa trích xuất được nội dung. [Kaggle discussion](https://www.kaggle.com/c/santander-product-recommendation/discussion/26809)
- PyTorch cung cấp BCEWithLogitsLoss để kết hợp sigmoid với BCE ổn định và hỗ trợ reduction="none". Cơ chế mask và hai target modes là thiết kế triển khai ở trên. [PyTorch documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.modules.loss.BCEWithLogitsLoss.html)
- DEC học representation và cluster assignment đồng thời. [Xie et al., ICML 2016](https://arxiv.org/abs/1511.06335)
- DAEGC học graph attention embedding với reconstruction và self-training clustering. Graph nhóm đại diện, cách suy luận top-r và macro W trong kế hoạch là phương án thích nghi do project đề xuất. [Wang et al., IJCAI 2019](https://ijcai.org/proceedings/2019/509)
- GATConv hỗ trợ edge_attr và xuất attention_weights. Các score attention phụ thuộc cạnh, node và normalization trong mô hình. [PyTorch Geometric documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GATConv.html)
- MiniBatchKMeans có fit/partial_fit, sample_weight và predict cho dữ liệu mới. [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html)

Các cấu hình, grid và cách pooling ở tài liệu là điểm khởi đầu cho thí nghiệm. Tài liệu chưa xác nhận phiên bản framework trong repo và chưa thực hiện training. Các baseline đang chạy được tiếp nhận theo thông tin người dùng.
