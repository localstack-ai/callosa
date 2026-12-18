use callosa::api::build_router;
use callosa::config::AppConfig;
use callosa::state::AppState;
use clap::Parser;
use std::path::PathBuf;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

#[derive(Parser, Debug)]
#[command(
    name = "callosa",
    version,
    about = "Auto-discovering Locira companion OpenAI proxy and cognitive studio"
)]
struct Cli {
    /// Override bind host for this launch (default from saved state.json, or 0.0.0.0)
    #[arg(long)]
    host: Option<String>,

    /// Override listen port for this launch (default from saved state.json, or 8790)
    #[arg(long)]
    port: Option<u16>,

    /// Do not automatically open the GUI in a web browser
    #[arg(long)]
    no_open: bool,

    /// Path to persistent state JSON file
    #[arg(long)]
    config: Option<PathBuf>,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "callosa=info".into()),
        )
        .init();

    let cli = Cli::parse();
    let state_path = cli.config.unwrap_or_else(AppConfig::default_state_path);
    let mut cfg = AppConfig::load_or_default(&state_path);

    if let Some(h) = cli.host {
        cfg.server.host = h;
    }
    if let Some(p) = cli.port {
        cfg.server.port = p;
    }
    cfg.normalize();

    let bind_addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    let initial_listener = TcpListener::bind(&bind_addr)
        .await
        .unwrap_or_else(|e| panic!("Failed to bind Callosa to {bind_addr}: {e}"));
    let actual_port = initial_listener
        .local_addr()
        .map(|a| a.port())
        .unwrap_or(cfg.server.port);
    cfg.server.port = actual_port;

    let should_open_browser = cfg.server.auto_open_browser && !cli.no_open;
    let (rebind_tx, mut rebind_rx) = mpsc::channel::<TcpListener>(4);
    let state = AppState::new(cfg, state_path, Some(rebind_tx));
    {
        let mut active = state.inner.active_bind.write().await;
        active.1 = actual_port;
    }

    let status = state.run_rescan().await;
    print_startup_banner(&status);

    if should_open_browser {
        let gui_url = status.urls.local_gui_url.clone();
        std::thread::spawn(move || {
            let _ = open::that(gui_url);
        });
    }

    let mut listener = initial_listener;
    loop {
        let app = build_router(state.clone());
        let next_listener = tokio::select! {
            res = axum::serve(listener, app) => {
                if let Err(e) = res {
                    tracing::error!("Server error: {e}");
                }
                break;
            }
            maybe_new = rebind_rx.recv() => {
                maybe_new
            }
        };

        match next_listener {
            Some(new_l) => {
                if let Ok(addr) = new_l.local_addr() {
                    tracing::info!("Rebound Callosa listener to http://{addr}");
                }
                listener = new_l;
            }
            None => break,
        }
    }
}

fn print_startup_banner(status: &callosa::state::StatusPayload) {
    println!();
    println!("  Callosa v2.0 is running");
    println!("  ----------------------------------------");
    println!("  GUI (Local)     : {}", status.urls.local_gui_url);
    if let Some(lan_gui) = &status.urls.lan_gui_url {
        println!("  GUI (LAN)       : {lan_gui}");
    }
    println!("  Agent Base URL  : {}", status.urls.local_agent_url);
    if let Some(lan_agent) = &status.urls.lan_agent_url {
        println!("  Agent LAN URL   : {lan_agent}");
    }
    println!(
        "  Default Model   : {}",
        status
            .effective_default_model
            .as_deref()
            .unwrap_or("(none found yet - click Rescan in GUI)")
    );
    println!(
        "  Locira          : {}",
        status
            .discovery
            .locira
            .as_ref()
            .map(|l| format!("{} ({} brains)", l.url, l.brain_count))
            .unwrap_or_else(|| "not detected (pass-through mode)".to_string())
    );
    println!("  ----------------------------------------");
    println!();
}
