use anyhow::Result;
use eframe::egui;

use plot_dec_rust::app::ViewerApp;

fn main() -> Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([1600.0, 980.0]),
        ..Default::default()
    };

    eframe::run_native(
        "plot_dec_rust viewer",
        options,
        Box::new(|cc| Ok(Box::new(ViewerApp::new(cc)))),
    )
    .map_err(|err| anyhow::anyhow!(err.to_string()))
}
