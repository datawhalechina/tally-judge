import { defineConfig } from "blume";

const inter = {
  name: "Inter",
  variants: [
    { src: "../node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2" },
    { src: "../node_modules/@fontsource-variable/inter/files/inter-latin-wght-italic.woff2" },
  ],
};

const repository = "https://github.com/datawhalechina/tally-judge";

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
    sidebar: {
      display: "flat",
      items: [
        "/",
        {
          label: "评测",
          root: "/evaluate",
          items: [
            "/evaluate",
            {
              label: "快速开始",
              items: [
                "/evaluate/installation",
                "/evaluate/quickstart",
              ],
            },
            {
              label: "评测设计与选型",
              items: [
                "/evaluate/evaluation-flow",
                "/evaluate/metric-selection",
              ],
            },
            {
              label: "评测场景",
              items: [
                {
                  label: "RAG 评测",
                  display: "group",
                  items: [
                    "/evaluate/rag/quickstart",
                    "/evaluate/rag/metrics",
                    "/evaluate/rag/workflow",
                    "/evaluate/rag/synthesis",
                  ],
                },
                {
                  label: "Agent 评测",
                  display: "group",
                  items: ["/evaluate/agent", "/evaluate/agent/traces"],
                },
                "/evaluate/conversation",
                "/evaluate/text2sql",
                "/evaluate/runs/scoring-rules",
              ],
            },
            {
              label: "运行与比较",
              items: [
                {
                  label: "应用与套件",
                  display: "group",
                  items: [
                    "/evaluate/runs/applications",
                    "/evaluate/runs/suites",
                  ],
                },
                {
                  label: "对比与追踪",
                  display: "group",
                  items: [
                    "/evaluate/runs/results",
                    "/evaluate/runs/analysis",
                    "/evaluate/runs/events",
                  ],
                },
                {
                  label: "缓存、优化与门禁",
                  display: "group",
                  items: [
                    "/evaluate/runs/cache-and-retry",
                    "/evaluate/runs/optimization",
                    "/evaluate/runs/ci",
                  ],
                },
              ],
            },
            {
              label: "参考与排障",
              items: [
                "/evaluate/reference/fields",
                "/evaluate/reference/metrics",
                "/evaluate/reference/status",
                "/evaluate/reference/api",
                "/evaluate/reference/cli",
                "/evaluate/reference/suite-config",
                "/evaluate/reference/judge-prompts",
                "/evaluate/reference/glossary",
                "/evaluate/reference/ragas",
                "/evaluate/troubleshooting",
              ],
            },
          ],
        },
        {
          label: "插件",
          root: "/plugins",
          items: [
            "/plugins",
            {
              label: "框架与平台接入",
              items: [
                "/plugins/dify",
                "/plugins/ragflow-fastgpt",
                "/plugins/langchain",
                "/plugins/deepagents",
              ],
            },
            {
              label: "通用运行与管理",
              items: ["/plugins/runners", "/plugins/usage", "/plugins/catalog"],
            },
            {
              label: "插件开发",
              items: [
                "/plugins/sdk",
                "/plugins/metrics",
                "/plugins/model-adapters",
                "/plugins/registration-and-tests",
              ],
            },
          ],
        },
      ],
    },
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
  toc: { minHeadingLevel: 2, maxHeadingLevel: 3 },
  github: { owner: "datawhalechina", repo: "tally-judge", dir: "docs" },
  footer: {
    links: [
      { label: "Apache 2.0 许可证", href: `${repository}/blob/main/LICENSE` },
      { label: "问题反馈", href: `${repository}/issues` },
    ],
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
