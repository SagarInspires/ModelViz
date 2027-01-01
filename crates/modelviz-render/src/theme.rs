//! Configurable visual styles and color palettes.

use modelviz_core::{EdgeKind, NodeCategory};

/// Publication style presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisualStyle {
    /// True 3D isometric tensor-volume & QKV stacked-plate paper atlas (CVPR / NeurIPS).
    Atlas,
    /// Clean, restrained Nature/IEEE scientific figure style.
    Scientific,
    /// NeurIPS / ICML vertical orthogonal diagram (*Attention Is All You Need* style).
    Paper,
    /// Precise engineering diagram with subtle grid and explicit annotations.
    Technical,
    /// Sleek modern dark canvas with 3D-inspired stacked blocks and soft gradients.
    Modern,
}

impl VisualStyle {
    /// Parses a style name case-insensitively.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "atlas" | "figure" | "cvpr" | "3d-paper" => Some(Self::Atlas),
            "paper" | "neurips" | "icml" | "vaswani" => Some(Self::Paper),
            "scientific" | "sci" => Some(Self::Scientific),
            "technical" | "tech" | "blueprint" => Some(Self::Technical),
            "modern" | "dark" | "3d" => Some(Self::Modern),
            _ => None,
        }
    }

    /// Canonical string label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Atlas => "atlas",
            Self::Scientific => "scientific",
            Self::Paper => "paper",
            Self::Technical => "technical",
            Self::Modern => "modern",
        }
    }
}

/// Complete resolved color & typography theme derived from a [`VisualStyle`].
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    /// Selected visual style.
    pub style: VisualStyle,
    /// Canvas background color.
    pub bg: &'static str,
    /// Header/footer chrome background.
    pub surface: &'static str,
    /// Primary text color.
    pub text_primary: &'static str,
    /// Secondary muted text color.
    pub text_secondary: &'static str,
    /// Subtle hairline border color.
    pub border: &'static str,
    /// Group container background fill.
    pub group_fill: &'static str,
    /// Group container stroke color.
    pub group_stroke: &'static str,
    /// Card background fill.
    pub card_fill: &'static str,
    /// Accent dot/grid color (optional).
    pub grid_dot: Option<&'static str>,
    /// Primary title font stack.
    pub font_title: &'static str,
    /// Body/label font stack.
    pub font_body: &'static str,
    /// Monospace font stack for shapes & op signatures.
    pub font_mono: &'static str,
    /// Whether to render soft drop shadows & 3D offset layers.
    pub use_depth_fx: bool,
    /// Corner radius for standard node cards.
    pub card_radius: f64,
}

impl Theme {
    /// Returns the resolved theme for a [`VisualStyle`].
    #[must_use]
    pub const fn for_style(style: VisualStyle) -> Self {
        match style {
            VisualStyle::Scientific | VisualStyle::Paper | VisualStyle::Atlas => Self {
                style,
                bg: "#FFFFFF",
                surface: "#F8FAFC",
                text_primary: "#0F172A",
                text_secondary: "#475569",
                border: "#CBD5E1",
                group_fill: "rgba(241, 245, 249, 0.72)",
                group_stroke: "#94A3B8",
                card_fill: "#FFFFFF",
                grid_dot: None,
                font_title: "Georgia, 'Times New Roman', serif",
                font_body: "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif",
                font_mono: "ui-monospace, 'Cascadia Mono', Consolas, monospace",
                use_depth_fx: false,
                card_radius: 6.0,
            },
            VisualStyle::Technical => Self {
                style,
                bg: "#F4F7FB",
                surface: "#EBF1F8",
                text_primary: "#0B192C",
                text_secondary: "#334E68",
                border: "#9FB3C8",
                group_fill: "rgba(226, 236, 248, 0.65)",
                group_stroke: "#627D98",
                card_fill: "#FFFFFF",
                grid_dot: Some("#CBD5E1"),
                font_title: "system-ui, -apple-system, 'Segoe UI', sans-serif",
                font_body: "system-ui, -apple-system, 'Segoe UI', sans-serif",
                font_mono: "ui-monospace, 'Cascadia Mono', Consolas, monospace",
                use_depth_fx: false,
                card_radius: 4.0,
            },
            VisualStyle::Modern => Self {
                style,
                bg: "#0B1120",
                surface: "#111827",
                text_primary: "#F1F5F9",
                text_secondary: "#94A3B8",
                border: "#334155",
                group_fill: "rgba(30, 41, 59, 0.55)",
                group_stroke: "#475569",
                card_fill: "#172033",
                grid_dot: Some("#1E293B"),
                font_title: "system-ui, -apple-system, 'Segoe UI', sans-serif",
                font_body: "system-ui, -apple-system, 'Segoe UI', sans-serif",
                font_mono: "ui-monospace, 'Cascadia Mono', Consolas, monospace",
                use_depth_fx: true,
                card_radius: 10.0,
            },
        }
    }

    /// Returns `(accent_stroke, soft_header_fill)` for a semantic [`NodeCategory`].
    #[must_use]
    pub const fn category_colors(&self, cat: NodeCategory) -> (&'static str, &'static str) {
        match (self.style, cat) {
            (VisualStyle::Modern, NodeCategory::Io) => ("#38BDF8", "#0C4A6E"),
            (VisualStyle::Modern, NodeCategory::Convolution) => ("#60A5FA", "#1E3A8A"),
            (VisualStyle::Modern, NodeCategory::Attention) => ("#C084FC", "#4C1D95"),
            (VisualStyle::Modern, NodeCategory::Linear) => ("#34D399", "#064E3B"),
            (VisualStyle::Modern, NodeCategory::Normalization) => ("#FBBF24", "#78350F"),
            (VisualStyle::Modern, NodeCategory::Activation) => ("#FB923C", "#7C2D12"),
            (VisualStyle::Modern, NodeCategory::Pooling) => ("#2DD4BF", "#134E4A"),
            (VisualStyle::Modern, NodeCategory::Structural) => ("#F472B6", "#831843"),
            (VisualStyle::Modern, NodeCategory::Embedding) => ("#818CF8", "#312E81"),
            (VisualStyle::Modern, NodeCategory::Recurrent) => ("#FB7185", "#881337"),
            (VisualStyle::Modern, NodeCategory::Graph) => ("#22D3EE", "#164E63"),
            (VisualStyle::Modern, NodeCategory::Classical) => ("#A3E635", "#365314"),
            (VisualStyle::Modern, NodeCategory::Regularization) => ("#94A3B8", "#334155"),
            (VisualStyle::Modern, NodeCategory::Custom) => ("#E2E8F0", "#475569"),

            (_, NodeCategory::Io) => ("#0284C7", "#E0F2FE"),
            (_, NodeCategory::Convolution) => ("#2563EB", "#DBEAFE"),
            (_, NodeCategory::Attention) => ("#7C3AED", "#EDE9FE"),
            (_, NodeCategory::Linear) => ("#059669", "#D1FAE5"),
            (_, NodeCategory::Normalization) => ("#D97706", "#FEF3C7"),
            (_, NodeCategory::Activation) => ("#EA580C", "#FFEDD5"),
            (_, NodeCategory::Pooling) => ("#0D9488", "#CCFBF1"),
            (_, NodeCategory::Structural) => ("#DB2777", "#FCE7F3"),
            (_, NodeCategory::Embedding) => ("#4F46E5", "#E0E7FF"),
            (_, NodeCategory::Recurrent) => ("#E11D48", "#FFE4E6"),
            (_, NodeCategory::Graph) => ("#0891B2", "#CFFAFE"),
            (_, NodeCategory::Classical) => ("#65A30D", "#ECFCCB"),
            (_, NodeCategory::Regularization) => ("#64748B", "#F1F5F9"),
            (_, NodeCategory::Custom) => ("#475569", "#E2E8F0"),
        }
    }

    /// Returns `(stroke_color, stroke_width, dash_array)` for an [`EdgeKind`].
    #[must_use]
    pub const fn edge_style(&self, kind: EdgeKind) -> (&'static str, f64, &'static str) {
        match (self.style, kind) {
            (VisualStyle::Modern, EdgeKind::DataFlow) => ("#94A3B8", 1.8, ""),
            (VisualStyle::Modern, EdgeKind::ResidualSkip) => ("#F472B6", 2.0, "6,4"),
            (VisualStyle::Modern, EdgeKind::SkipConcat) => ("#22D3EE", 2.0, "7,4"),
            (VisualStyle::Modern, EdgeKind::AttentionMap) => ("#C084FC", 1.8, "3,3"),
            (VisualStyle::Modern, EdgeKind::RecurrentState) => ("#FB7185", 2.0, "5,3"),
            (VisualStyle::Modern, EdgeKind::MessagePassing) => ("#22D3EE", 1.9, ""),
            (VisualStyle::Modern, EdgeKind::EnsembleVote) => ("#A3E635", 1.8, "4,3"),
            (VisualStyle::Modern, EdgeKind::ControlFlow) => ("#FBBF24", 1.6, "2,3"),

            (_, EdgeKind::DataFlow) => ("#334155", 1.6, ""),
            (_, EdgeKind::ResidualSkip) => ("#DB2777", 1.8, "6,3"),
            (_, EdgeKind::SkipConcat) => ("#0891B2", 1.8, "6,3"),
            (_, EdgeKind::AttentionMap) => ("#7C3AED", 1.6, "3,3"),
            (_, EdgeKind::RecurrentState) => ("#E11D48", 1.8, "5,3"),
            (_, EdgeKind::MessagePassing) => ("#0891B2", 1.7, ""),
            (_, EdgeKind::EnsembleVote) => ("#4D7C0F", 1.6, "4,3"),
            (_, EdgeKind::ControlFlow) => ("#B45309", 1.5, "2,3"),
        }
    }
}
