//! The airgap-theme palette the web page uses, as egui colours and visuals.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct Pal {
    pub(super) bg: Color32,
    pub(super) panel: Color32,
    pub(super) sunken: Color32,
    pub(super) text: Color32,
    pub(super) dim: Color32,
    pub(super) faint: Color32,
    pub(super) line: Color32,
    pub(super) grid: Color32,
    pub(super) track: Color32,
    pub(super) cyan: Color32,
    pub(super) teal: Color32,
    pub(super) amber: Color32,
    pub(super) red: Color32,
    pub(super) violet: Color32,
    pub(super) green: Color32,
    pub(super) blue: Color32,
    pub(super) pink: Color32,
    pub(super) lime: Color32,
    pub(super) unk: Color32,
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

impl Pal {
    pub(super) const DARK: Pal = Pal {
        bg: rgb(0x05080d),
        panel: rgb(0x0b131d),
        sunken: rgb(0x070b11),
        text: rgb(0xd7e6f3),
        dim: rgb(0x9bafc3),
        faint: rgb(0x859ab1),
        line: Color32::from_rgba_premultiplied(13, 28, 36, 36),
        grid: Color32::from_rgba_premultiplied(2, 8, 9, 9),
        track: Color32::from_rgba_premultiplied(15, 15, 15, 15),
        cyan: rgb(0x3fd8ff),
        teal: rgb(0x2ef0c0),
        amber: rgb(0xffb547),
        red: rgb(0xff7688),
        violet: rgb(0xbc9aff),
        green: rgb(0x54df94),
        blue: rgb(0x79b5ff),
        pink: rgb(0xff7ad9),
        lime: rgb(0xb6f36b),
        unk: rgb(0x4a5563),
    };

    pub(super) const LIGHT: Pal = Pal {
        bg: rgb(0xeef3f8),
        panel: rgb(0xffffff),
        sunken: rgb(0xf3f6f9),
        text: rgb(0x0d1b2a),
        dim: rgb(0x43596f),
        faint: rgb(0x50647b),
        line: Color32::from_rgba_premultiplied(3, 13, 21, 36),
        grid: Color32::from_rgba_premultiplied(0, 5, 8, 15),
        track: Color32::from_rgba_premultiplied(2, 4, 7, 23),
        cyan: rgb(0x005a7e),
        teal: rgb(0x009676),
        amber: rgb(0x854600),
        red: rgb(0xb31839),
        violet: rgb(0x6036b8),
        green: rgb(0x006438),
        blue: rgb(0x164fba),
        pink: rgb(0xc4369c),
        lime: rgb(0x5a8f10),
        unk: rgb(0xa7b3c0),
    };

    pub(super) fn of(ui: &egui::Ui) -> Pal {
        if ui.visuals().dark_mode {
            Pal::DARK
        } else {
            Pal::LIGHT
        }
    }

    /// The theme fill the web page gives a name.
    pub(super) fn fill(&self, name: &str) -> Color32 {
        match name {
            "pink" => self.pink,
            "teal" => self.teal,
            "lime" => self.lime,
            "violet" => self.violet,
            "amber" => self.amber,
            "red" => self.red,
            "blue" => self.blue,
            "cyan" => self.cyan,
            "green" => self.green,
            _ => self.unk,
        }
    }

    pub(super) fn kind(&self, kind: &str) -> Color32 {
        self.fill(kind_fill(kind))
    }
}

fn kind_fill(kind: &str) -> &'static str {
    match kind {
        "LLM" => "pink",
        "embedding" => "teal",
        "speech" => "lime",
        "AI" => "violet",
        "compute" => "amber",
        "video" => "red",
        "3D" | "browser" => "blue",
        "compositor" | "system" => "unk",
        _ => "cyan",
    }
}

pub(super) fn segment_fill(kind: &str) -> &'static str {
    match kind {
        "weights" => "pink",
        "kv" => "amber",
        "compute" => "violet",
        "runtime" => "teal",
        _ => "unk",
    }
}

pub(super) fn visuals(p: Pal, dark: bool) -> egui::Visuals {
    let mut v = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    v.panel_fill = p.bg;
    v.window_fill = p.panel;
    v.extreme_bg_color = p.sunken;
    v.faint_bg_color = p.grid;
    v.hyperlink_color = p.cyan;
    v.override_text_color = Some(p.text);
    v.weak_text_color = Some(p.faint);
    v.widgets.noninteractive.bg_stroke.color = p.line;
    v.selection.bg_fill = p.cyan.gamma_multiply(0.3);
    v.selection.stroke.color = p.cyan;
    v
}
