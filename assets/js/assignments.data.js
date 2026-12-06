// Nội dung panel cho tab A2 (tab A1 dùng a1-plan.data.js, tab E1/E2/E3 dùng
// e1-plan.data.js + e1-plan.js/e2-plan.js/e3-plan.js).
// Key trùng với id của thẻ tab trong index.html.
window.ASSIGNMENT_PANELS = {
  a2: {
    code: "A2",
    label: "BÀI TẬP LỚN · CHỦ ĐỀ TỰ CHỌN",
    deadline: "02/11 · 16/11/2026",
    title: "InstructPix2Pix: chỉnh sửa ảnh theo câu lệnh",
    lead: "Fine-tune checkpoint InstructPix2Pix trên IP2P-1000 (cùng nguồn với paper) và MagicBrush (ảnh thật, lệnh do người viết), chọn mốc train trên validation, so sánh với pretrained trên test bằng phân tích theo cặp và phân tích paper gốc.",
    deliverables: {
      title: "Sản phẩm cần nộp",
      items: [
        "Pipeline và mã nguồn",
        "So sánh pretrained và fine-tune",
        "Phân tích paper",
        "Báo cáo và video demo",
      ],
    },
    milestones: [
      {
        code: "A2.1",
        deadline: "02/11/2026",
        title: "Chủ đề và kế hoạch",
        topics: ["Chủ đề", "Paper", "Dữ liệu", "Kế hoạch pipeline"],
      },
      {
        code: "A2.2",
        deadline: "16/11/2026",
        title: "Hoàn thiện bài tập lớn",
        topics: [
          "Pipeline",
          "Pretrained vs fine-tune",
          "Phân tích paper",
          "Báo cáo",
          "Video demo",
        ],
      },
    ],
    resources: [
      ["A2.1 · Kế hoạch", "Xem PDF", "reports/A2.1_Plan.pdf"],
      ["A2.2 · Báo cáo", "Xem PDF", "reports/A2.2_Report.pdf"],
      ["Mã nguồn", "A2/README.md", "https://github.com/truong1501/SDH_HK261_CO5085/blob/main/A2/README.md"],
      ["Video demo", "Google Drive", "https://drive.google.com/drive/folders/1XC5rPfI-knL9KTuuWsE1Pk0rgLol5A2X?usp=drive_link"],
      ["Paper", "InstructPix2Pix · CVPR 2023", "https://arxiv.org/abs/2211.09800"],
    ],
  },
};
