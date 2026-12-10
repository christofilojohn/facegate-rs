//! ROC and DET plots (PNG and SVG) with `plotters`.

use std::path::Path;

use anyhow::{anyhow, Result};
use plotters::coord::Shift;
use plotters::prelude::*;

use crate::metrics::RocPoint;

/// One labelled curve, e.g. `("fp32", &points)`.
pub type Curve<'a> = (&'a str, &'a [RocPoint]);

const COLORS: [RGBColor; 4] = [
    RGBColor(31, 119, 180),
    RGBColor(214, 39, 40),
    RGBColor(44, 160, 44),
    RGBColor(148, 103, 189),
];
const FMR_FLOOR: f64 = 1e-4;
const SIZE: (u32, u32) = (900, 640);

fn err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow!("plotting: {e}")
}

/// ROC: true match rate (1 - FNMR) against FMR on a log axis.
fn draw_roc<DB: DrawingBackend>(root: DrawingArea<DB, Shift>, curves: &[Curve]) -> Result<()> {
    root.fill(&WHITE).map_err(err)?;
    let y_min = curves
        .iter()
        .flat_map(|(_, pts)| pts.iter())
        .filter(|p| p.fmr >= FMR_FLOOR)
        .map(|p| 1.0 - p.fnmr)
        .fold(1.0f64, f64::min);
    let y_lo = ((y_min - 0.005) * 100.0).floor() / 100.0;
    let mut chart = ChartBuilder::on(&root)
        .caption("ROC (LFW, 6,000 pairs)", ("sans-serif", 26))
        .margin(20)
        .x_label_area_size(50)
        .y_label_area_size(70)
        .build_cartesian_2d((FMR_FLOOR..1.0).log_scale(), y_lo.max(0.0)..1.0005)
        .map_err(err)?;
    chart
        .configure_mesh()
        .x_desc("False match rate (FMR)")
        .y_desc("True match rate (1 - FNMR)")
        .x_label_formatter(&|v| format!("{v:.0e}"))
        .y_label_formatter(&|v| format!("{v:.3}"))
        .draw()
        .map_err(err)?;
    for (i, (label, points)) in curves.iter().enumerate() {
        let color = COLORS[i % COLORS.len()];
        let series = points
            .iter()
            .filter(|p| p.fmr >= FMR_FLOOR)
            .map(|p| (p.fmr, 1.0 - p.fnmr));
        chart
            .draw_series(LineSeries::new(series, color.stroke_width(2)))
            .map_err(err)?
            .label(*label)
            .legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], color.stroke_width(2)));
    }
    chart
        .configure_series_labels()
        .position(SeriesLabelPosition::LowerRight)
        .background_style(WHITE.mix(0.9))
        .border_style(BLACK)
        .draw()
        .map_err(err)?;
    root.present().map_err(err)
}

/// DET: FNMR against FMR, both on log axes.
fn draw_det<DB: DrawingBackend>(root: DrawingArea<DB, Shift>, curves: &[Curve]) -> Result<()> {
    root.fill(&WHITE).map_err(err)?;
    let mut chart = ChartBuilder::on(&root)
        .caption("DET (LFW, 6,000 pairs)", ("sans-serif", 26))
        .margin(20)
        .x_label_area_size(50)
        .y_label_area_size(70)
        .build_cartesian_2d((FMR_FLOOR..1.0).log_scale(), (FMR_FLOOR..1.0).log_scale())
        .map_err(err)?;
    chart
        .configure_mesh()
        .x_desc("False match rate (FMR)")
        .y_desc("False non-match rate (FNMR)")
        .x_label_formatter(&|v| format!("{v:.0e}"))
        .y_label_formatter(&|v| format!("{v:.0e}"))
        .draw()
        .map_err(err)?;
    for (i, (label, points)) in curves.iter().enumerate() {
        let color = COLORS[i % COLORS.len()];
        let series = points
            .iter()
            .filter(|p| p.fmr >= FMR_FLOOR && p.fnmr >= FMR_FLOOR)
            .map(|p| (p.fmr, p.fnmr));
        chart
            .draw_series(LineSeries::new(series, color.stroke_width(2)))
            .map_err(err)?
            .label(*label)
            .legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], color.stroke_width(2)));
    }
    chart
        .configure_series_labels()
        .position(SeriesLabelPosition::UpperRight)
        .background_style(WHITE.mix(0.9))
        .border_style(BLACK)
        .draw()
        .map_err(err)?;
    root.present().map_err(err)
}

/// Write `<dir>/roc_<name>.{png,svg}` and `<dir>/det_<name>.{png,svg}`.
pub fn write_plots(dir: &Path, name: &str, curves: &[Curve]) -> Result<Vec<std::path::PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let mut written = Vec::new();
    for kind in ["roc", "det"] {
        let draw = |root_png: Option<DrawingArea<BitMapBackend, Shift>>,
                    root_svg: Option<DrawingArea<SVGBackend, Shift>>|
         -> Result<()> {
            match (kind, root_png, root_svg) {
                ("roc", Some(r), _) => draw_roc(r, curves),
                ("roc", _, Some(r)) => draw_roc(r, curves),
                (_, Some(r), _) => draw_det(r, curves),
                (_, _, Some(r)) => draw_det(r, curves),
                _ => Ok(()),
            }
        };
        let png = dir.join(format!("{kind}_{name}.png"));
        draw(
            Some(BitMapBackend::new(&png, SIZE).into_drawing_area()),
            None,
        )?;
        let svg = dir.join(format!("{kind}_{name}.svg"));
        draw(None, Some(SVGBackend::new(&svg, SIZE).into_drawing_area()))?;
        written.push(png);
        written.push(svg);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics;
    use crate::protocol::{split_scores, testing::synthetic_pairs};

    #[test]
    fn writes_non_empty_png_and_svg_files() {
        let (genuine, impostor) = split_scores(&synthetic_pairs(100, 3));
        let curve = metrics::roc(&genuine, &impostor);
        let dir = std::env::temp_dir().join(format!("facegate-plots-{}", std::process::id()));
        let files = write_plots(&dir, "test", &[("synthetic", &curve)]).unwrap();
        assert_eq!(files.len(), 4);
        for f in &files {
            assert!(std::fs::metadata(f).unwrap().len() > 500, "{}", f.display());
        }
        let svg = std::fs::read_to_string(dir.join("roc_test.svg")).unwrap();
        assert!(svg.contains("<svg") && svg.contains("False match rate"));
        std::fs::remove_dir_all(dir).ok();
    }
}
