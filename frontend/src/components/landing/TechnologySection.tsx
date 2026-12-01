export function TechnologySection() {
  return (
    <section id="technology" className="lp-section">
      <div className="lp-wrap">
        <div className="lp-section-head">
          <div className="lp-eyebrow">03 / Architecture &amp; Verified Benchmarks</div>
          <h2>Intelligence in Every Frame.</h2>
          <p>
            Kiến trúc 5 tầng kết hợp thị giác máy tính GPU FP16 và hình học sân bóng 105×68 m,
            đã kiểm chứng trên tập chuẩn SoccerNet SN-GSR-2024 (SNGS-060).
          </p>
        </div>

        <div className="lp-bento">
          <article className="lp-bento-card span-7">
            <div>
              <div className="lp-eyebrow">01 · Computer Vision</div>
              <h3 style={{ fontSize: 22, marginBottom: 8 }}>YOLOv8x FP16 + ByteTrack + CMC</h3>
              <p style={{ margin: 0, color: '#a9abb3', fontSize: 14.5, lineHeight: 1.6 }}>
                Nhận diện theo mini-batch 8 khung hình trên GPU kết hợp bù chuyển động máy quay (Sparse Optical Flow CMC),
                giữ ổn định quỹ đạo và mã định danh cầu thủ ngay cả khi camera lia nhanh.
              </p>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
              <span className="lp-mono" style={{ fontSize: 12, color: '#d7bc8b' }}>
                12.5 FPS · Batch 8 · RTX 3050 1.46 GB VRAM
              </span>
              <svg width="86" height="32" viewBox="0 0 86 32" aria-hidden="true">
                <rect x="2" y="4" width="20" height="24" rx="2" fill="none" stroke="#d7bc8b" strokeWidth="1.3" />
                <rect x="33" y="8" width="20" height="20" rx="2" fill="none" stroke="#7eb2dd" strokeWidth="1.3" />
                <rect x="64" y="5" width="20" height="22" rx="2" fill="none" stroke="#d7bc8b" strokeWidth="1.3" />
              </svg>
            </div>
          </article>

          <article className="lp-bento-card span-5">
            <div>
              <div className="lp-eyebrow">02 · Spatial Intelligence</div>
              <h3 style={{ fontSize: 22, marginBottom: 8 }}>PnLCalib 3D Camera Mapping</h3>
              <p style={{ margin: 0, color: '#a9abb3', fontSize: 14.5, lineHeight: 1.6 }}>
                Hiệu chỉnh tự động từ điểm mốc &amp; vạch sân kết hợp nối cầu quang học LK giúp quy đổi chính xác về sân 105×68 m.
              </p>
            </div>
            <div className="lp-mono" style={{ fontSize: 22, color: '#d7bc8b', fontWeight: 700 }}>
              0.68 m MAE
            </div>
          </article>

          <article className="lp-bento-card span-4">
            <div>
              <div className="lp-eyebrow">03 · Player Intelligence</div>
              <h3 style={{ fontSize: 19, marginBottom: 8 }}>SigLIP FP16 + PCA KMeans</h3>
              <p style={{ margin: 0, color: '#a9abb3', fontSize: 14, lineHeight: 1.6 }}>
                Phân loại màu áo tự động từ vùng thân trên kết hợp khóa phiếu theo chuỗi theo dõi, loại bỏ nhiễu đổi đội.
              </p>
            </div>
            <div className="lp-mono" style={{ fontSize: 18, color: '#7eb2dd', fontWeight: 700 }}>
              90.6% Team Acc
            </div>
          </article>

          <article className="lp-bento-card span-4">
            <div>
              <div className="lp-eyebrow">04 · Ball Intelligence</div>
              <h3 style={{ fontSize: 19, marginBottom: 8 }}>ROI Tracking + Batched Slicer</h3>
              <p style={{ margin: 0, color: '#a9abb3', fontSize: 14, lineHeight: 1.6 }}>
                Theo dõi bóng bằng vùng tìm kiếm thích ứng kết hợp quét toàn khung 640×640 theo batch và lọc nhiễu ngoài sân.
              </p>
            </div>
            <div className="lp-mono" style={{ fontSize: 18, color: '#d7bc8b', fontWeight: 700 }}>
              0.67 m Ball MAE
            </div>
          </article>

          <article className="lp-bento-card span-4">
            <div>
              <div className="lp-eyebrow">05 · Tactical Understanding</div>
              <h3 style={{ fontSize: 19, marginBottom: 8 }}>Sa bàn &amp; Trợ lý AI Tiếng Việt</h3>
              <p style={{ margin: 0, color: '#a9abb3', fontSize: 14, lineHeight: 1.6 }}>
                Tổng hợp kiểm soát bóng, đường tuyến, bảng chiến thuật tương tác và hỏi đáp tiếng Việt 100% bám dữ liệu thật.
              </p>
            </div>
            <div className="lp-mono" style={{ fontSize: 13, color: '#b5b8c2' }}>
              Zero-Hallucination Grounding
            </div>
          </article>
        </div>
      </div>
    </section>
  );
}
