"use client";

import { useMemo, useState } from "react";
import resourceData from "./resources.json";

type Language = "en" | "zh";
type ResourceLink = { label: string; url: string };
type Resource = {
  id: number;
  title: string;
  section: string;
  category: string;
  year: string;
  kind: string;
  links: ResourceLink[];
};

const resources = resourceData as Resource[];

const filters = [
  { key: "all", en: "All resources", zh: "全部资源" },
  { key: "datasets", en: "Datasets & tools", zh: "数据集与工具" },
  { key: "yolo", en: "YOLO", zh: "YOLO" },
  { key: "u-net", en: "U-Net", zh: "U-Net" },
  { key: "transformer", en: "Transformers", zh: "Transformer" },
  { key: "cnn", en: "CNN", zh: "CNN" },
  { key: "generative", en: "Generative AI", zh: "生成式 AI" },
  { key: "learning", en: "Learning paradigms", zh: "学习范式" },
  { key: "inference", en: "Deployment", zh: "部署加速" },
];

const architectureRows = [
  {
    year: "2020",
    name: "CNN foundations",
    zh: "CNN 基础模型",
    detail: "Classification and local feature extraction",
    detailZh: "分类与局部特征提取",
  },
  {
    year: "2021",
    name: "YOLO + U-Net",
    zh: "YOLO + U-Net",
    detail: "Real-time detection meets pixel-level segmentation",
    detailZh: "实时检测走向像素级分割",
  },
  {
    year: "2022",
    name: "Attention + Transformers",
    zh: "注意力机制 + Transformer",
    detail: "Global context and long-range dependencies",
    detailZh: "全局语境与长距离依赖",
  },
  {
    year: "2023",
    name: "Multimodal perception",
    zh: "多模态感知",
    detail: "RGB, depth, LiDAR and inertial signals converge",
    detailZh: "RGB、深度、LiDAR 与惯性信号融合",
  },
  {
    year: "2024",
    name: "Generative AI",
    zh: "生成式 AI",
    detail: "GANs and diffusion models address data scarcity",
    detailZh: "GAN 与扩散模型缓解数据稀缺",
  },
  {
    year: "2025",
    name: "Foundation + edge",
    zh: "基础模型 + 边缘部署",
    detail: "Promptable models move toward real-world systems",
    detailZh: "可提示模型走向真实道路系统",
  },
];

const stages = [
  {
    n: "01",
    en: "Landscape",
    zh: "研究版图",
    body: "Publication trends, geography, institutions and keyword clusters.",
    bodyZh: "出版趋势、地理分布、研究机构与关键词聚类。",
  },
  {
    n: "02",
    en: "Data",
    zh: "数据维度",
    body: "RGB, depth, LiDAR, UAV, multimodal sensing, annotation and augmentation.",
    bodyZh: "RGB、深度、LiDAR、无人机、多传感器、标注与增强。",
  },
  {
    n: "03",
    en: "Models",
    zh: "模型维度",
    body: "Classification, detection, segmentation and generative architectures.",
    bodyZh: "分类、目标检测、语义分割与生成式架构。",
  },
  {
    n: "04",
    en: "Learning",
    zh: "学习范式",
    body: "From full supervision to transfer, weak, self-supervised and foundation models.",
    bodyZh: "从全监督走向迁移、弱监督、自监督与基础模型。",
  },
  {
    n: "05",
    en: "Deployment",
    zh: "工程部署",
    body: "Compression, pruning, distillation, edge inference and operational reliability.",
    bodyZh: "压缩、剪枝、蒸馏、边缘推理与运行可靠性。",
  },
];

function matchesFilter(resource: Resource, active: string) {
  const section = resource.section.toLowerCase();
  const category = resource.category.toLowerCase();
  if (active === "all") return true;
  if (active === "datasets") {
    return ["open-source datasets", "label tools", "classical base models"].includes(section);
  }
  if (active === "generative") return category === "gan" || category === "diffusion models";
  if (active === "learning") return section === "learning paradigms";
  if (active === "inference") return section === "inference acceleration";
  return category.includes(active);
}

export default function Home() {
  const [language, setLanguage] = useState<Language>("en");
  const [query, setQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState("all");
  const [year, setYear] = useState("all");
  const [visible, setVisible] = useState(12);

  const isZh = language === "zh";
  const t = (en: string, zh: string) => (isZh ? zh : en);

  const filteredResources = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    return resources.filter((resource) => {
      const searchable = `${resource.title} ${resource.section} ${resource.category} ${resource.year}`.toLowerCase();
      return (
        matchesFilter(resource, activeFilter) &&
        (year === "all" || resource.year === year) &&
        (!normalizedQuery || searchable.includes(normalizedQuery))
      );
    });
  }, [activeFilter, query, year]);

  return (
    <main>
      <header className="site-header">
        <a className="brand" href="#top" aria-label="Pavement AI Review home">
          <span className="brand-mark" aria-hidden="true"><i /><i /></span>
          <span>PAVEMENT / AI</span>
        </a>
        <nav className="desktop-nav" aria-label="Primary navigation">
          <a href="#map">{t("Research map", "研究图谱")}</a>
          <a href="#evidence">{t("Evidence", "研究证据")}</a>
          <a href="#library">{t("Library", "资源库")}</a>
          <a href="#about">{t("About", "关于论文")}</a>
        </nav>
        <button
          className="language-toggle"
          type="button"
          onClick={() => setLanguage(isZh ? "en" : "zh")}
          aria-label={isZh ? "Switch to English" : "切换到中文"}
        >
          <span className={!isZh ? "active" : ""}>EN</span>
          <span className={isZh ? "active" : ""}>中</span>
        </button>
      </header>

      <section className="hero" id="top">
        <div className="hero-grid" aria-hidden="true" />
        <div className="hero-copy">
          <div className="eyebrow"><span>Systematic survey</span><b>2020—2025</b></div>
          <h1>
            {t("Reading the road", "读懂道路")}
            <span>{t("with deep learning.", "表面的深度学习信号。")}</span>
          </h1>
          <p className="hero-deck">
            {t(
              "A field guide to automated pavement surface distress assessment—connecting evidence, sensing, models, learning strategies and real-world deployment.",
              "一份面向自动化路面病害评估的研究地图：把文献证据、感知设备、模型架构、学习策略与真实部署串联起来。",
            )}
          </p>
          <div className="hero-actions">
            <a className="button button-dark" href="#map">
              {t("Explore the survey", "探索综述")} <span aria-hidden="true">↘</span>
            </a>
            <a className="button button-light" href="#library">
              {t("Search 691 resources", "检索 691 项资源")}
            </a>
          </div>
          <p className="author-line">
            <span>{t("Led by", "第一作者")}</span> Junlong Liu · Oklahoma State University
          </p>
        </div>

        <div className="hero-visual">
          <div className="visual-label"><span>FIELD / 06</span><b>{t("Surface objects", "路面对象")}</b></div>
          <img src="/figures/distress-types.png" alt="Six pavement surface objects: crack, pothole, rutting, patch, sealed crack, and worn lane marking" />
          <div className="scan-line" aria-hidden="true" />
          <div className="visual-caption">
            <span>{t("What the models see", "模型看见什么")}</span>
            <b>CRACK · POTHOLE · RUTTING</b>
          </div>
        </div>

        <div className="hero-stats" aria-label="Survey highlights">
          <div><strong>724</strong><span>{t("papers reviewed", "篇入选论文")}</span></div>
          <div><strong>5</strong><span>{t("pipeline dimensions", "个研究维度")}</span></div>
          <div><strong>691</strong><span>{t("linked resources", "项开放资源")}</span></div>
          <div><strong>6 yrs</strong><span>{t("of fast evolution", "快速演进")}</span></div>
        </div>
      </section>

      <section className="section section-map" id="map">
        <div className="section-heading">
          <div><span className="section-number">01</span><span className="kicker">{t("The research map", "研究全景图")}</span></div>
          <h2>{t("One connected pipeline—", "一条完整链路——")}<em>{t("from evidence to edge.", "从文献证据到边缘部署。")}</em></h2>
          <p>{t(
            "The survey reframes a fragmented literature as a single operational system. Every decision upstream—how data is found, sensed and labeled—shapes what can be modeled and deployed downstream.",
            "这篇综述将分散的研究重新组织成一套完整系统。上游的数据检索、采集与标注，会持续影响下游模型能够学习什么、又能在哪里部署。",
          )}</p>
        </div>

        <figure className="workflow-figure">
          <img src="/figures/review-workflow.png" alt="Systematic review workflow connecting bibliometric, data, model, and inference dimensions" />
          <figcaption>{t("Fig. 2 · The review’s full technical workflow", "图 2 · 综述的完整技术工作流")}</figcaption>
        </figure>

        <div className="stage-list">
          {stages.map((stage) => (
            <article key={stage.n} className="stage-card">
              <span>{stage.n}</span>
              <h3>{isZh ? stage.zh : stage.en}</h3>
              <p>{isZh ? stage.bodyZh : stage.body}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="section evidence-section" id="evidence">
        <div className="section-heading compact">
          <div><span className="section-number">02</span><span className="kicker">{t("What the evidence says", "文献证据告诉我们什么")}</span></div>
          <h2>{t("The field is scaling—", "研究正在加速——")}<em>{t("and changing shape.", "而且正在改变形态。")}</em></h2>
        </div>

        <div className="evidence-grid">
          <article className="evidence-card trend-card">
            <div className="card-label"><span>A</span><b>{t("Publication momentum", "发文趋势")}</b></div>
            <img src="/figures/publication-trend.png" alt="Bar chart showing publication growth from 2020 through 2025" />
            <p>{t("Annual publications rise sharply after 2021, with another step-change from 2024 to 2025.", "2021 年后发文量明显上升，2024 至 2025 年再次快速跃升。")}</p>
          </article>

          <article className="evidence-card map-card">
            <div className="card-label"><span>B</span><b>{t("A global research topic", "全球研究版图")}</b></div>
            <img src="/figures/geographic-distribution.png" alt="World map showing publication frequency by country" />
            <div className="stat-pair"><strong>75.7%</strong><span>{t("of publications come from China and the United States", "的论文来自中国和美国")}</span></div>
          </article>

          <article className="evidence-card keyword-card">
            <div className="card-label"><span>C</span><b>{t("The dominant language", "高频研究语言")}</b></div>
            <img src="/figures/keyword-cloud.png" alt="Word cloud of high-frequency research keywords" />
            <p>{t("Deep learning, CNN and crack detection dominate; segmentation appears more often than object detection.", "深度学习、CNN 与裂缝检测占据主导；分割任务的出现频率高于目标检测。")}</p>
          </article>

          <article className="evidence-card insight-card">
            <div className="card-label"><span>D</span><b>{t("Four unresolved gaps", "四个关键缺口")}</b></div>
            <ol>
              <li><b>01</b><span>{t("Dataset diversity", "数据集多样性")}</span></li>
              <li><b>02</b><span>{t("Multimodal representation fusion", "多模态表征融合")}</span></li>
              <li><b>03</b><span>{t("Scalable learning with fewer labels", "低标注成本的可扩展学习")}</span></li>
              <li><b>04</b><span>{t("Real-time, resource-aware deployment", "实时且资源受限的部署")}</span></li>
            </ol>
          </article>
        </div>
      </section>

      <section className="section sensing-section">
        <div className="section-heading side-by-side">
          <div>
            <div><span className="section-number">03</span><span className="kicker">{t("Data dimension", "数据维度")}</span></div>
            <h2>{t("No single sensor", "没有一种传感器")}<em>{t("sees the whole road.", "能够看见完整道路。")}</em></h2>
          </div>
          <p>{t(
            "Accuracy, coverage, cost and robustness pull in different directions. Multisensor fusion is becoming the practical route to a more complete and reliable surface model.",
            "精度、覆盖范围、成本与鲁棒性往往彼此制约。多传感器融合正在成为建立更完整、更可靠路面模型的现实路径。",
          )}</p>
        </div>

        <div className="sensing-layout">
          <figure className="sensing-figure">
            <img src="/figures/sensing-modalities.png" alt="RGB camera, depth camera, LiDAR, UAV and multi-sensor pavement data collection devices" />
            <figcaption>{t("Fig. 9 · Data collection devices reviewed in the survey", "图 9 · 综述覆盖的数据采集设备")}</figcaption>
          </figure>
          <div className="modality-list">
            <article><span>RGB</span><h3>{t("Fast + affordable", "快速、经济")}</h3><p>{t("Large-scale visual inspection, but no explicit depth.", "适合大规模视觉巡检，但缺少显式深度。")}</p></article>
            <article><span>3D</span><h3>{t("Geometry aware", "具备几何感知")}</h3><p>{t("Depth, volume and surface profile—with higher cost.", "可测量深度、体积与表面轮廓，但成本更高。")}</p></article>
            <article><span>UAV</span><h3>{t("Wide-area coverage", "广域覆盖")}</h3><p>{t("Accesses large networks and hard-to-reach locations.", "覆盖大型路网与难以到达的位置。")}</p></article>
            <article><span>FUSION</span><h3>{t("Complementary signals", "互补信号")}</h3><p>{t("Vision, depth and inertial cues verify one another.", "视觉、深度与惯性信息可以相互验证。")}</p></article>
          </div>
        </div>
      </section>

      <section className="section model-section">
        <div className="section-heading side-by-side">
          <div>
            <div><span className="section-number">04</span><span className="kicker">{t("Model evolution", "模型演进")}</span></div>
            <h2>{t("From local features", "从局部特征")}<em>{t("to global reasoning.", "走向全局推理。")}</em></h2>
          </div>
          <p>{t(
            "The dominant trajectory moves from classification to localization, precise segmentation, global context and finally cross-modal, promptable intelligence.",
            "主线从分类走向定位、精细分割、全局语境，最终迈向跨模态与可提示的智能系统。",
          )}</p>
        </div>

        <div className="timeline">
          {architectureRows.map((row, index) => (
            <article key={row.year} className="timeline-row">
              <span className="timeline-year">{row.year}</span>
              <span className="timeline-node" aria-hidden="true"><i /></span>
              <div><small>0{index + 1}</small><h3>{isZh ? row.zh : row.name}</h3><p>{isZh ? row.detailZh : row.detail}</p></div>
            </article>
          ))}
        </div>

        <div className="model-insight">
          <img src="/figures/architecture-heatmap.png" alt="Heatmap showing study frequency of AI model architectures from 2020 to 2025" />
          <div>
            <span className="mini-kicker">{t("A signal in the heatmap", "热力图中的信号")}</span>
            <h3>{t("YOLO scales. Transformers accelerate. Foundation models arrive.", "YOLO 持续扩展，Transformer 快速增长，基础模型开始进入。")}</h3>
            <p>{t(
              "YOLO variants dominate recent applied studies. Transformer research rises sharply after 2022, while SAM and diffusion models begin appearing around 2024—evidence of a shift beyond conventional backbones.",
              "YOLO 变体主导近期应用研究；Transformer 在 2022 年后快速增长，SAM 与扩散模型于 2024 年前后开始出现，表明研究正在超越传统骨干网络。",
            )}</p>
          </div>
        </div>
      </section>

      <section className="section learning-section">
        <div className="learning-copy">
          <div className="section-heading compact">
            <div><span className="section-number">05</span><span className="kicker">{t("Learning + deployment", "学习与部署")}</span></div>
            <h2>{t("Better labels are costly.", "高质量标注成本高。")}
              <em>{t("Better systems cannot be.", "可靠系统不能高不可攀。")}</em>
            </h2>
          </div>
          <p>{t(
            "The field is reducing its dependence on exhaustive annotation while demanding models that run on vehicles, UAVs, phones and edge units. Annotation efficiency and inference efficiency now belong to the same design problem.",
            "研究正在降低对密集标注的依赖，同时要求模型能够运行在车辆、无人机、手机和边缘设备上。标注效率与推理效率，已经成为同一个系统设计问题。",
          )}</p>
          <div className="learning-tags" aria-label="Learning paradigms">
            {[
              ["Transfer", "迁移学习"], ["Semi-supervised", "半监督"], ["Weakly supervised", "弱监督"],
              ["Self-supervised", "自监督"], ["Unsupervised", "无监督"], ["Foundation models", "基础模型"],
            ].map(([en, zh]) => <span key={en}>{isZh ? zh : en}</span>)}
          </div>
          <div className="deployment-note">
            <span>{t("Deployment stack", "部署技术栈")}</span>
            <p>{t("Lightweight backbones · pruning · knowledge distillation · hardware-aware acceleration · edge computing", "轻量骨干 · 模型剪枝 · 知识蒸馏 · 硬件感知加速 · 边缘计算")}</p>
          </div>
        </div>
        <figure className="learning-figure">
          <img src="/figures/learning-paradigms.png" alt="Publication frequencies for weakly supervised, unsupervised, transfer, semi-supervised, self-supervised and reinforcement learning" />
          <figcaption>{t("Fig. 11 · Publications by learning paradigm", "图 11 · 各类学习范式的发文趋势")}</figcaption>
        </figure>
      </section>

      <section className="section library-section" id="library">
        <div className="library-intro">
          <div className="section-heading compact">
            <div><span className="section-number">06</span><span className="kicker">{t("Open research library", "开放研究资源库")}</span></div>
            <h2>{t("The repository,", "把 GitHub 仓库")}<em>{t("made navigable.", "变成可检索网站。")}</em></h2>
          </div>
          <p>{t(
            "Search the public literature map assembled for the review: datasets, annotation tools, base models, architectures, learning paradigms and inference acceleration studies.",
            "检索为这篇综述整理的公开研究地图：包括数据集、标注工具、基础模型、模型架构、学习范式与推理加速研究。",
          )}</p>
          <a href="https://github.com/JunlongCode/Paper-review-for-pavement" target="_blank" rel="noreferrer">
            {t("View source repository", "查看源 GitHub 仓库")} <span aria-hidden="true">↗</span>
          </a>
        </div>

        <div className="library-controls">
          <label className="search-box">
            <span className="sr-only">{t("Search resources", "搜索资源")}</span>
            <span aria-hidden="true">⌕</span>
            <input
              type="search"
              value={query}
              onChange={(event) => {
                setQuery(event.target.value);
                setVisible(12);
              }}
              placeholder={t("Search paper titles, models, tasks…", "搜索论文、模型或任务…")}
            />
          </label>
          <label className="year-select">
            <span>{t("Year", "年份")}</span>
            <select
              value={year}
              onChange={(event) => {
                setYear(event.target.value);
                setVisible(12);
              }}
            >
              <option value="all">{t("All years", "全部年份")}</option>
              {["2025", "2024", "2023", "2022", "2021", "2020"].map((item) => <option key={item}>{item}</option>)}
            </select>
          </label>
        </div>

        <div className="filter-row" role="group" aria-label="Resource filters">
          {filters.map((filter) => (
            <button
              key={filter.key}
              type="button"
              className={activeFilter === filter.key ? "active" : ""}
              onClick={() => {
                setActiveFilter(filter.key);
                setVisible(12);
              }}
            >
              {isZh ? filter.zh : filter.en}
            </button>
          ))}
        </div>

        <div className="results-meta">
          <span>{filteredResources.length} {t("matching resources", "项匹配资源")}</span>
          <span>{t("Curated from the public GitHub index", "来自公开 GitHub 索引")}</span>
        </div>

        <div className="resource-grid">
          {filteredResources.slice(0, visible).map((resource) => (
            <article className="resource-card" key={resource.id}>
              <div className="resource-topline">
                <span>{resource.kind}</span>
                <span>{resource.year || "REFERENCE"}</span>
              </div>
              <h3>{resource.title}</h3>
              <div className="resource-tags">
                <span>{resource.category}</span>
                {resource.section !== resource.category && <span>{resource.section}</span>}
              </div>
              <div className="resource-links">
                {resource.links.slice(0, 3).map((link, index) => (
                  <a key={`${link.url}-${index}`} href={link.url} target="_blank" rel="noreferrer">
                    {link.label} <span aria-hidden="true">↗</span>
                  </a>
                ))}
              </div>
            </article>
          ))}
        </div>

        {filteredResources.length === 0 && (
          <div className="empty-state">{t("No matches yet. Try a broader term or another category.", "暂未找到结果，请尝试更宽泛的关键词或其他类别。")}</div>
        )}

        {visible < filteredResources.length && (
          <button className="load-more" type="button" onClick={() => setVisible((count) => count + 12)}>
            {t("Load 12 more", "再加载 12 项")} <span aria-hidden="true">↓</span>
          </button>
        )}
      </section>

      <section className="section about-section" id="about">
        <div className="about-title">
          <span className="mini-kicker">{t("The paper", "论文信息")}</span>
          <h2>Deep Learning in Automated Pavement Surface Distress Assessment: A Systematic Survey</h2>
        </div>
        <div className="about-copy">
          <p>{t(
            "A systematic, end-to-end synthesis of deep learning for pavement condition assessment, authored by researchers at Oklahoma State University, Hunan University, and the Federal Highway Administration.",
            "一项针对路面状况评估深度学习技术的系统性、端到端综述，由俄克拉荷马州立大学、湖南大学与美国联邦公路管理局研究人员共同完成。",
          )}</p>
          <p className="authors">Junlong Liu · Kundan Parajulee · Yiyang Zhou · Xinyang Du · Yiming Yang · Joshua Qiang Li · Amir Golalipour</p>
          <div className="about-actions">
            <a className="button button-accent" href="/deep-learning-pavement-distress-survey.pdf" target="_blank">
              {t("Read the manuscript", "阅读论文 PDF")} <span aria-hidden="true">↗</span>
            </a>
            <a className="button button-outline" href="https://github.com/JunlongCode/Paper-review-for-pavement" target="_blank" rel="noreferrer">
              GitHub <span aria-hidden="true">↗</span>
            </a>
          </div>
        </div>
      </section>

      <footer>
        <div className="footer-brand"><span className="brand-mark" aria-hidden="true"><i /><i /></span><b>PAVEMENT / AI</b></div>
        <p>{t("An interactive companion to the systematic survey.", "这篇系统综述的交互式研究伴侣。")}</p>
        <a href="#top">{t("Back to top", "返回顶部")} ↑</a>
      </footer>
    </main>
  );
}
