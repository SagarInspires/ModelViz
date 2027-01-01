//! Structural and metadata validation for [`ModelGraph`].

use std::collections::{BTreeMap, BTreeSet};

use crate::{CoverageStatus, ModelGraph, NodeId};

/// Severity of a validation finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValidationSeverity {
    /// Informational note.
    Info,
    /// Potential issue that does not invalidate the graph.
    Warning,
    /// Structural error that must be fixed.
    Error,
}

impl ValidationSeverity {
    /// Canonical string label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// A single validation issue found on a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationIssue {
    /// Issue severity.
    pub severity: ValidationSeverity,
    /// Machine-readable rule code.
    pub code: String,
    /// Human-readable message.
    pub message: String,
    /// Optional node associated with this issue.
    pub node_id: Option<NodeId>,
}

/// Machine-readable validation report emitted alongside figures.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationReport {
    /// Name of the validated model.
    pub model_name: String,
    /// Whether zero errors were found.
    pub is_valid: bool,
    /// Percentage of nodes with verified coverage (`0.0..=100.0`).
    pub verified_coverage_pct: f64,
    /// Individual findings in deterministic order.
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    /// Count of issues at a given severity.
    #[must_use]
    pub fn count(&self, severity: ValidationSeverity) -> usize {
        self.issues.iter().filter(|i| i.severity == severity).count()
    }
}

/// Validates structural integrity, references, cycles, and coverage of a [`ModelGraph`].
#[must_use]
pub fn validate_graph(graph: &ModelGraph) -> ValidationReport {
    let mut issues = Vec::new();

    // 1. Check duplicate node IDs
    let mut node_ids = BTreeSet::new();
    for node in &graph.nodes {
        if !node_ids.insert(&node.id) {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "DUPLICATE_NODE_ID".to_string(),
                message: format!("duplicate node id '{}'", node.id),
                node_id: Some(node.id.clone()),
            });
        }
    }

    // 2. Check duplicate group IDs
    let mut group_ids = BTreeSet::new();
    for group in &graph.groups {
        if !group_ids.insert(&group.id) {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "DUPLICATE_GROUP_ID".to_string(),
                message: format!("duplicate group id '{}'", group.id),
                node_id: None,
            });
        }
    }

    // 3. Check dangling group references & coverage warnings
    let mut verified_count = 0usize;
    for node in &graph.nodes {
        if let Some(ref gid) = node.group {
            if !group_ids.contains(gid) {
                issues.push(ValidationIssue {
                    severity: ValidationSeverity::Warning,
                    code: "MISSING_GROUP".to_string(),
                    message: format!("node '{}' references unknown group '{gid}'", node.id),
                    node_id: Some(node.id.clone()),
                });
            }
        }

        if node.params.trainable > node.params.total {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "INVALID_PARAM_COUNT".to_string(),
                message: format!(
                    "node '{}' has trainable ({}) > total ({})",
                    node.id, node.params.trainable, node.params.total
                ),
                node_id: Some(node.id.clone()),
            });
        }

        if node.coverage == CoverageStatus::Verified {
            verified_count += 1;
        } else {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Info,
                code: "NON_VERIFIED_COVERAGE".to_string(),
                message: format!(
                    "node '{}' has coverage status '{}'",
                    node.id,
                    node.coverage.label()
                ),
                node_id: Some(node.id.clone()),
            });
        }
    }

    // 4. Check duplicate edge IDs & dangling edge endpoints
    let mut edge_ids = BTreeSet::new();
    let mut adj: BTreeMap<&NodeId, Vec<&NodeId>> = BTreeMap::new();
    for edge in &graph.edges {
        if !edge_ids.insert(&edge.id) {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "DUPLICATE_EDGE_ID".to_string(),
                message: format!("duplicate edge id '{}'", edge.id),
                node_id: None,
            });
        }
        if !node_ids.contains(&edge.source) {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "DANGLING_EDGE_SOURCE".to_string(),
                message: format!(
                    "edge '{}' references missing source '{}'",
                    edge.id, edge.source
                ),
                node_id: None,
            });
        }
        if !node_ids.contains(&edge.target) {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "DANGLING_EDGE_TARGET".to_string(),
                message: format!(
                    "edge '{}' references missing target '{}'",
                    edge.id, edge.target
                ),
                node_id: None,
            });
        }
        if !edge.kind.allows_cycle()
            && node_ids.contains(&edge.source)
            && node_ids.contains(&edge.target)
        {
            adj.entry(&edge.source).or_default().push(&edge.target);
        }
    }

    // 5. Check for unexpected cycles on non-recurrent edges (DFS 3-color)
    let mut state: BTreeMap<&NodeId, u8> = BTreeMap::new(); // 0=unvisited, 1=visiting, 2=done
    for node in &graph.nodes {
        if state.get(&node.id).copied().unwrap_or(0) == 0 {
            let mut stack: Vec<(&NodeId, usize)> = vec![(&node.id, 0)];
            state.insert(&node.id, 1);
            while let Some((curr, idx)) = stack.last_mut() {
                let neighbors = adj.get(*curr).map_or(&[][..], Vec::as_slice);
                if *idx < neighbors.len() {
                    let next = neighbors[*idx];
                    *idx += 1;
                    match state.get(next).copied().unwrap_or(0) {
                        0 => {
                            state.insert(next, 1);
                            stack.push((next, 0));
                        }
                        1 => {
                            issues.push(ValidationIssue {
                                severity: ValidationSeverity::Error,
                                code: "UNEXPECTED_CYCLE".to_string(),
                                message: format!(
                                    "unexpected cycle detected involving node '{next}' on non-recurrent edge"
                                ),
                                node_id: Some(next.clone()),
                            });
                        }
                        _ => {}
                    }
                } else {
                    state.insert(*curr, 2);
                    stack.pop();
                }
            }
        }
    }

    // 6. Check declared inputs/outputs exist
    for id in &graph.inputs {
        if !node_ids.contains(id) {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "MISSING_INPUT_NODE".to_string(),
                message: format!("declared input node '{id}' does not exist"),
                node_id: Some(id.clone()),
            });
        }
    }
    for id in &graph.outputs {
        if !node_ids.contains(id) {
            issues.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "MISSING_OUTPUT_NODE".to_string(),
                message: format!("declared output node '{id}' does not exist"),
                node_id: Some(id.clone()),
            });
        }
    }

    let is_valid = !issues
        .iter()
        .any(|i| i.severity == ValidationSeverity::Error);
    let verified_coverage_pct = if graph.nodes.is_empty() {
        100.0
    } else {
        (verified_count as f64 / graph.nodes.len() as f64) * 100.0
    };

    ValidationReport {
        model_name: graph.name.clone(),
        is_valid,
        verified_coverage_pct,
        issues,
    }
}
