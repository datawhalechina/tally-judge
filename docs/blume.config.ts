import { defineConfig } from "blume";

const inter = {
  name: "Inter",
  variants: [
    { src: "../node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2" },
    { src: "../node_modules/@fontsource-variable/inter/files/inter-latin-wght-italic.woff2" },
  ],
};

const products = [
  { label: "评测", path: "/evaluate" },
  { label: "插件", path: "/plugins" },
  // { label: "可视化", path: "/visualization" },
];

export default defineConfig({
  title: "TallyJudge",
  description: "用 Python 和命令行评测 RAG、Agent 与 Text2SQL，比较运行结果并开发自定义指标。",
  content: { root: ".", exclude: ["public/**"] },
  deployment: { site: process.env.DOCS_SITE, base: process.env.DOCS_BASE || "/" },
  logo: { image: "/icon.png", text: "TallyJudge" },
  i18n: {
    defaultLocale: "zh-CN",
    locales: [{ code: "zh-CN", label: "简体中文" }],
  },
  navigation: {
    // Tabs scope the page tree and pagination; the header dropdown switches products.
    tabs: products,
    sidebar: { display: "flat" },
    selectors: [
      {
        kind: "product",
        label: "文档区",
        items: [{ label: "首页", path: "/" }, ...products],
      },
    ],
  },
  theme: {
    fonts: {
      display: inter,
      body: inter,
      mono: {
        name: "Paper Mono",
        variants: [{ src: "../assets/fonts/PaperMono-Variable.woff2" }],
      },
    },
  },
  search: { indexing: { includeCodeBlocks: true } },
  markdown: { code: { wrap: true } },
  toc: { minHeadingLevel: 2, maxHeadingLevel: 2 },
  github: { owner: "datawhalechina", repo: "tally-judge", dir: "docs" },
  footer: {
    links: [{ label: "报告文档问题", href: "https://github.com/datawhalechina/tally-judge/issues" }],
  },
  seo: { og: { enabled: false } },
  ai: {
    openInChat: ["claude", "chatgpt", "cursor"],
  },
  export: true,
  dateFormat: { dateStyle: "long" },
  lastModified: "git",
  feedback: { comments: true },
});
