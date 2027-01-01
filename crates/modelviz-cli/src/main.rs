//! ModelViz CLI: render publication-grade model figures, interactive HTML, and comparisons.

#![forbid(unsafe_code)]

mod zoo;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::process::ExitCode;

use modelviz_core::{graph_from_json, graph_to_json, validate_graph, validation_to_json};
use modelviz_render::{render_comparison_svg, render_html, render_svg, RenderOptions, VisualStyle};

fn print_usage() {
    eprintln!(
        "ModelViz v{} — Typesafe ML/DL visual representation engine\n\
         \n\
         USAGE:\n\
         \x20 modelviz list\n\
         \x20 modelviz render <model> [--style modern|scientific|technical] [--format svg|html|json] [--out <path>]\n\
         \x20 modelviz render-ir <json-path|-> [--style modern|scientific|technical] [--format svg|html|json] [--out <path>]\n\
         \x20 modelviz validate <model>\n\
         \x20 modelviz validate-ir <json-path|->\n\
         \x20 modelviz compare <model_a> <model_b> [--style modern|scientific|technical] [--out <path>]\n\
         \x20 modelviz compare-ir <json_a> <json_b> [--style modern|scientific|technical] [--out <path>]\n\
         \x20 modelviz gallery [--out-dir <dir>]\n\
         \n\
         MODELS: {}",
        env!("CARGO_PKG_VERSION"),
        zoo::MODEL_NAMES.join(", ")
    );
}

fn read_input(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(buf)
    } else {
        fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))
    }
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_style(args: &[String]) -> Result<VisualStyle, String> {
    match flag_value(args, "--style") {
        Some(raw) => VisualStyle::parse(&raw)
            .ok_or_else(|| format!("unknown style '{raw}' (use modern, scientific, or technical)")),
        None => Ok(VisualStyle::Modern),
    }
}

fn write_output(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
        }
    }
    fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn run(args: &[String]) -> Result<(), String> {
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "list" => {
            for name in zoo::MODEL_NAMES {
                if let Ok(g) = zoo::get_model(name) {
                    println!("{name:<15} {:<32} {}", g.name, g.family.display_name());
                }
            }
            Ok(())
        }
        "validate" => {
            let model_name = args
                .get(1)
                .ok_or_else(|| "missing <model> argument".to_string())?;
            let graph = zoo::get_model(model_name).map_err(|e| e.to_string())?;
            let report = validate_graph(&graph);
            print!("{}", validation_to_json(&report));
            if report.is_valid {
                Ok(())
            } else {
                Err("validation reported errors".to_string())
            }
        }
        "render" => {
            let model_name = args
                .get(1)
                .ok_or_else(|| "missing <model> argument".to_string())?;
            let style = parse_style(args)?;
            let format = flag_value(args, "--format").unwrap_or_else(|| "svg".to_string());
            let graph = zoo::get_model(model_name).map_err(|e| e.to_string())?;
            let output = match format.to_ascii_lowercase().as_str() {
                "svg" => render_svg(
                    &graph,
                    RenderOptions {
                        style,
                        ..RenderOptions::default()
                    },
                ),
                "html" => render_html(&graph, style),
                "json" => graph_to_json(&graph),
                other => return Err(format!("unknown format '{other}' (use svg, html, or json)")),
            };
            if let Some(out_path) = flag_value(args, "--out") {
                write_output(Path::new(&out_path), &output)?;
                println!("Saved {out_path}");
            } else {
                print!("{output}");
            }
            Ok(())
        }
        "render-ir" => {
            let src = args
                .get(1)
                .ok_or_else(|| "missing <json-path|-> argument".to_string())?;
            let style = parse_style(args)?;
            let format = flag_value(args, "--format").unwrap_or_else(|| "svg".to_string());
            let show_shapes = flag_value(args, "--show-shapes").as_deref() != Some("false");
            let show_params = flag_value(args, "--show-params").as_deref() != Some("false");
            let show_legend = flag_value(args, "--show-legend").as_deref() != Some("false");
            let show_header = flag_value(args, "--show-header").as_deref() != Some("false");
            let raw = read_input(src)?;
            let graph = graph_from_json(&raw).map_err(|e| e.to_string())?;
            let output = match format.to_ascii_lowercase().as_str() {
                "svg" => render_svg(
                    &graph,
                    RenderOptions {
                        style,
                        show_shapes,
                        show_params,
                        show_legend,
                        show_header,
                    },
                ),
                "html" => render_html(&graph, style),
                "json" => graph_to_json(&graph),
                other => return Err(format!("unknown format '{other}' (use svg, html, or json)")),
            };
            if let Some(out_path) = flag_value(args, "--out") {
                write_output(Path::new(&out_path), &output)?;
                println!("Saved {out_path}");
            } else {
                print!("{output}");
            }
            Ok(())
        }
        "validate-ir" => {
            let src = args
                .get(1)
                .ok_or_else(|| "missing <json-path|-> argument".to_string())?;
            let raw = read_input(src)?;
            let graph = graph_from_json(&raw).map_err(|e| e.to_string())?;
            let report = validate_graph(&graph);
            print!("{}", validation_to_json(&report));
            if report.is_valid {
                Ok(())
            } else {
                Err("validation reported errors".to_string())
            }
        }
        "compare" => {
            let a_name = args
                .get(1)
                .ok_or_else(|| "missing <model_a> argument".to_string())?;
            let b_name = args
                .get(2)
                .ok_or_else(|| "missing <model_b> argument".to_string())?;
            let style = parse_style(args)?;
            let a = zoo::get_model(a_name).map_err(|e| e.to_string())?;
            let b = zoo::get_model(b_name).map_err(|e| e.to_string())?;
            let svg = render_comparison_svg(&a, &b, style);
            if let Some(out_path) = flag_value(args, "--out") {
                write_output(Path::new(&out_path), &svg)?;
                println!("Saved {out_path}");
            } else {
                print!("{svg}");
            }
            Ok(())
        }
        "compare-ir" => {
            let a_path = args
                .get(1)
                .ok_or_else(|| "missing <json_a> argument".to_string())?;
            let b_path = args
                .get(2)
                .ok_or_else(|| "missing <json_b> argument".to_string())?;
            let style = parse_style(args)?;
            let a = graph_from_json(&read_input(a_path)?).map_err(|e| e.to_string())?;
            let b = graph_from_json(&read_input(b_path)?).map_err(|e| e.to_string())?;
            let svg = render_comparison_svg(&a, &b, style);
            if let Some(out_path) = flag_value(args, "--out") {
                write_output(Path::new(&out_path), &svg)?;
                println!("Saved {out_path}");
            } else {
                print!("{svg}");
            }
            Ok(())
        }
        "gallery" => {
            let out_dir = flag_value(args, "--out-dir").unwrap_or_else(|| "examples".to_string());
            let dir = Path::new(&out_dir);
            fs::create_dir_all(dir).map_err(|e| format!("failed to create dir: {e}"))?;
            for name in zoo::MODEL_NAMES {
                let g = zoo::get_model(name).map_err(|e| e.to_string())?;
                for style in [
                    VisualStyle::Modern,
                    VisualStyle::Scientific,
                    VisualStyle::Technical,
                ] {
                    let svg = render_svg(
                        &g,
                        RenderOptions {
                            style,
                            ..RenderOptions::default()
                        },
                    );
                    let path = dir.join(format!("{name}_{}.svg", style.label()));
                    write_output(&path, &svg)?;
                }
                let html = render_html(&g, VisualStyle::Modern);
                write_output(&dir.join(format!("{name}_explorer.html")), &html)?;
                let json = graph_to_json(&g);
                write_output(&dir.join(format!("{name}_ir.json")), &json)?;
            }
            let resnet = zoo::get_model("resnet").map_err(|e| e.to_string())?;
            let vit = zoo::get_model("transformer").map_err(|e| e.to_string())?;
            let cmp = render_comparison_svg(&resnet, &vit, VisualStyle::Modern);
            write_output(&dir.join("compare_resnet_vs_vit.svg"), &cmp)?;
            println!("Generated complete ModelViz gallery in {out_dir}");
            Ok(())
        }
        _ => {
            print_usage();
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
