//! Word and PDF exports in the layout of minutes: title, a table with date, time, length, place
//! and participants with their share of the talk, the minutes if there are some, then the
//! transcript by speaker.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::doc::Doc;
use crate::tr;
use crate::transcribe::clock;

/// Font families the PDF can use, the first one found: regular, bold, italic and bold italic.
const FONTS: [[&str; 4]; 5] = [
    [
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Italic.ttf",
        "/usr/share/fonts/noto/NotoSans-BoldItalic.ttf",
    ],
    [
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
    ],
    [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    ],
    [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
    ],
    [
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "C:\\Windows\\Fonts\\segoeuib.ttf",
        "C:\\Windows\\Fonts\\segoeuii.ttf",
        "C:\\Windows\\Fonts\\segoeuiz.ttf",
    ],
];

/// The first font family in `FONTS` with all four files.
fn font_family() -> Option<genpdf::fonts::FontFamily<genpdf::fonts::FontData>> {
    use genpdf::fonts::{FontData, FontFamily};
    FONTS.iter().find_map(|[regular, bold, italic, bold_italic]| {
        let load = |path: &str| FontData::load(path, None).ok();
        Some(FontFamily { regular: load(regular)?, bold: load(bold)?, italic: load(italic)?, bold_italic: load(bold_italic)? })
    })
}

/// A line of the minutes the language model wrote in Markdown.
#[derive(Debug, PartialEq)]
enum Block {
    /// "## …" is level 1, "### …" level 2.
    Heading(usize, String),
    Bullet(String),
    Text(String),
}

/// The minutes as headings, list items and text, without the Markdown marks.
fn blocks(minutes: &str) -> Vec<Block> {
    minutes
        .lines()
        .map(|l| l.trim().replace("**", ""))
        .filter(|l| !l.is_empty())
        .map(|line| {
            let hashes = line.chars().take_while(|&c| c == '#').count();
            if hashes > 0 {
                Block::Heading(hashes.saturating_sub(1).clamp(1, 2), line[hashes..].trim().to_string())
            } else if let Some(item) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
                Block::Bullet(item.trim().to_string())
            } else {
                Block::Text(line)
            }
        })
        .collect()
}

/// The minutes, with a heading "Zusammenfassung" in front unless they bring their own.
fn minutes(doc: &Doc) -> Option<Vec<Block>> {
    let mut blocks = blocks(doc.summary.as_deref().filter(|s| !s.trim().is_empty())?);
    if !matches!(blocks.first(), Some(Block::Heading(..))) {
        blocks.insert(0, Block::Heading(1, tr!("Zusammenfassung", "Summary").into()));
    }
    Some(blocks)
}

/// Each paragraph as its time, its speaker if known, and its text.
fn paragraphs(doc: &Doc) -> Vec<(String, Option<String>, String)> {
    doc.paragraphs()
        .iter()
        .map(|p| (clock(p.start), p.speaker.map(|sp| doc.name(sp).to_string()), doc.text_of(p)))
        .collect()
}

pub fn docx(doc: &Doc, path: &Path, marked: bool) -> Result<()> {
    std::fs::write(path, docx_bytes(doc, marked)?).context(tr!("Word-Datei konnte nicht geschrieben werden", "Could not write the Word file"))
}

/// The Word file. Title, headings and the list use Word's own styles, so that Google Docs and
/// Word show them as such, with an outline.
pub fn docx_bytes(doc: &Doc, marked: bool) -> Result<Vec<u8>> {
    use docx_rs::*;
    // docx-rs defines numbering 1 itself, as numbers.
    const BULLETS: usize = 2;
    let style = |id: &str, name: &str, size: usize, level: usize| {
        Style::new(id, StyleType::Paragraph).name(name).bold().size(size).outline_lvl(level)
    };
    let bullets = AbstractNumbering::new(BULLETS).add_level(
        Level::new(0, Start::new(1), NumberFormat::new("bullet"), LevelText::new("•"), LevelJc::new("left"))
            .indent(Some(360), Some(SpecialIndentType::Hanging(360)), None, None),
    );
    let mut file = Docx::new()
        .add_style(Style::new("Title", StyleType::Paragraph).name("Title").bold().size(40))
        .add_style(style("Heading1", "heading 1", 30, 0))
        .add_style(style("Heading2", "heading 2", 25, 1))
        .add_abstract_numbering(bullets)
        .add_numbering(Numbering::new(BULLETS, BULLETS))
        .add_paragraph(Paragraph::new().style("Title").add_run(Run::new().add_text(doc.title())));
    let heading = |level: usize, text: &str| {
        Paragraph::new().style(&format!("Heading{level}")).add_run(Run::new().add_text(text))
    };

    // The header as a table without lines: label on the left, value on the right.
    let cell = |run: Run, width: usize| {
        TableCell::new().width(width, WidthType::Dxa).add_paragraph(Paragraph::new().add_run(run))
    };
    let rows: Vec<TableRow> = doc
        .header()
        .into_iter()
        .map(|(label, value)| {
            let mut text = cell(Run::new(), 7000);
            for (i, line) in value.lines().enumerate() {
                let run = Run::new().add_text(line);
                text = if i == 0 { cell(run, 7000) } else { text.add_paragraph(Paragraph::new().add_run(run)) };
            }
            TableRow::new(vec![cell(Run::new().add_text(label).bold().color("555555"), 2000), text])
        })
        .collect();
    file = file.add_table(Table::new(rows).set_grid(vec![2000, 7000]).set_borders(TableBorders::with_empty()));

    if let Some(minutes) = minutes(doc) {
        for block in minutes {
            file = file.add_paragraph(match block {
                Block::Heading(level, text) => heading(level, &text),
                Block::Bullet(text) => Paragraph::new()
                    .numbering(NumberingId::new(BULLETS), IndentLevel::new(0))
                    .add_run(Run::new().add_text(text)),
                Block::Text(text) => Paragraph::new().add_run(Run::new().add_text(text)),
            });
        }
    }
    file = file.add_paragraph(heading(1, tr!("Transkript", "Transcript")));
    if marked {
        let note = Run::new().add_text(tr!("Gelb hinterlegt: nicht sicher erkannte Wörter.", "Highlighted in yellow: words not recognized with certainty.")).italic().color("777777");
        file = file.add_paragraph(Paragraph::new().add_run(note));
    }
    for (p, (time, speaker, text)) in doc.paragraphs().iter().zip(paragraphs(doc)) {
        let mut head = Paragraph::new().add_run(Run::new().add_text(format!("{time}  ")).color("777777"));
        if let Some(speaker) = speaker {
            head = head.add_run(Run::new().add_text(speaker).bold());
        }
        if let Some(note) = doc.paragraph_notes(p).filter(|_| marked) {
            head = head.add_run(Run::new().add_text(format!("  ({note})")).italic().color("B45309"));
        }
        let mut body = Paragraph::new();
        if marked {
            for (i, (word, unsure)) in doc.marked_words(p).into_iter().enumerate() {
                if i > 0 && !word.starts_with(['.', ',', '?', '!', ':', ';']) {
                    body = body.add_run(Run::new().add_text(" "));
                }
                let run = Run::new().add_text(word);
                body = body.add_run(if unsure { run.highlight("yellow") } else { run });
            }
        } else {
            body = body.add_run(Run::new().add_text(text));
        }
        file = file.add_paragraph(head).add_paragraph(body);
    }
    let mut out = std::io::Cursor::new(Vec::new());
    file.build().pack(&mut out).context(tr!("Word-Datei konnte nicht erstellt werden", "Could not create the Word file"))?;
    Ok(out.into_inner())
}

pub fn pdf(doc: &Doc, path: &Path, marked: bool) -> Result<()> {
    use genpdf::{Element as _, elements, style};
    let Some(family) = font_family() else {
        bail!(
            "{}",
            tr!("Keine Schrift für das PDF gefunden (Noto Sans, DejaVu Sans, Arial oder Segoe UI)", "No font found for the PDF (Noto Sans, DejaVu Sans, Arial or Segoe UI)")
        );
    };
    let mut pdf = genpdf::Document::new(family);
    pdf.set_title(doc.title());
    pdf.set_line_spacing(1.3);
    let mut decorator = genpdf::SimplePageDecorator::new();
    decorator.set_margins(18);
    pdf.set_page_decorator(decorator);

    let grey = style::Style::new().with_color(style::Color::Rgb(100, 100, 100));
    pdf.push(elements::Paragraph::new(doc.title()).styled(style::Style::new().bold().with_font_size(18)));
    pdf.push(elements::Break::new(0.5));
    for (label, value) in doc.header() {
        let line = elements::Paragraph::default()
            .styled_string(format!("{label}: "), grey.bold().with_font_size(10))
            .styled_string(value.replace('\n', " · "), style::Style::new().with_font_size(10));
        pdf.push(line);
    }
    let section = |title: &str| elements::Paragraph::new(title).styled(style::Style::new().bold().with_font_size(13));
    if let Some(minutes) = minutes(doc) {
        for block in minutes {
            match block {
                Block::Heading(1, text) => {
                    pdf.push(elements::Break::new(1.0));
                    pdf.push(section(&text));
                }
                Block::Heading(_, text) => {
                    pdf.push(elements::Break::new(0.4));
                    pdf.push(elements::Paragraph::new(text).styled(style::Style::new().bold().with_font_size(11)));
                }
                Block::Bullet(text) => pdf.push(elements::Paragraph::new(format!("•  {text}")).padded((0, 0, 0, 4))),
                Block::Text(text) => pdf.push(elements::Paragraph::new(text)),
            }
        }
    }
    pdf.push(elements::Break::new(1.0));
    pdf.push(section(tr!("Transkript", "Transcript")));
    let orange = style::Style::new().with_color(style::Color::Rgb(180, 83, 9));
    if marked {
        pdf.push(elements::Paragraph::new(tr!("Orange und kursiv: nicht sicher erkannte Wörter.", "Orange and italic: words not recognized with certainty.")).styled(grey.italic().with_font_size(9)));
    }
    for (p, (time, speaker, text)) in doc.paragraphs().iter().zip(paragraphs(doc)) {
        pdf.push(elements::Break::new(0.4));
        let mut head = elements::Paragraph::default().styled_string(format!("{time}  "), grey);
        if let Some(speaker) = speaker {
            head = head.styled_string(speaker, style::Style::new().bold());
        }
        if let Some(note) = doc.paragraph_notes(p).filter(|_| marked) {
            head = head.styled_string(format!("  ({note})"), orange.italic());
        }
        pdf.push(head);
        if marked {
            let mut body = elements::Paragraph::default();
            for (i, (word, unsure)) in doc.marked_words(p).into_iter().enumerate() {
                if i > 0 && !word.starts_with(['.', ',', '?', '!', ':', ';']) {
                    body = body.string(" ");
                }
                body = if unsure { body.styled_string(word, orange.italic()) } else { body.string(word) };
            }
            pdf.push(body);
        } else {
            pdf.push(elements::Paragraph::new(text));
        }
    }
    pdf.render_to_file(path).context(tr!("PDF konnte nicht geschrieben werden", "Could not write the PDF"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcribe::Segment;

    fn doc() -> Doc {
        Doc {
            id: "2026-12-11-120000".into(),
            duration: 8.0,
            segments: vec![
                Segment { start: 0.0, end: 3.0, text: "Grüß Gott, wir fangen an.".into(), speaker: Some(0), ..Segment::default() },
                Segment { start: 3.0, end: 6.0, text: "Gut, ich übernehme Punkt eins.".into(), speaker: Some(1), ..Segment::default() },
            ],
            names: vec!["Anna".into(), "Ben".into()],
            summary: Some("## Zusammenfassung\nPunkt eins übernimmt Ben.\n## Wer macht was\n- **Ben**: Punkt eins".into()),
            details: crate::doc::Details { start: "11.12.2026 14:00".into(), place: "Vereinsheim".into(), ..Default::default() },
            finished: true,
            ..Doc::default()
        }
    }

    /// A Word file as read back by docx-rs, as JSON.
    fn docx_json(path: &Path) -> String {
        docx_rs::read_docx(&std::fs::read(path).unwrap()).unwrap().json()
    }

    #[test]
    fn reads_the_minutes_markdown() {
        let text = "## Themen\n### Budget\n- **Anna**: dafür [00:12]\nEin Satz.";
        assert_eq!(
            blocks(text),
            [
                Block::Heading(1, "Themen".into()),
                Block::Heading(2, "Budget".into()),
                Block::Bullet("Anna: dafür [00:12]".into()),
                Block::Text("Ein Satz.".into()),
            ]
        );
    }

    #[test]
    fn writes_word_and_pdf() {
        let dir = std::env::temp_dir();
        let (word, pdf_path) = (dir.join("transcriber-test.docx"), dir.join("transcriber-test.pdf"));
        docx(&doc(), &word, true).unwrap();
        pdf(&doc(), &pdf_path, true).unwrap();
        assert!(std::fs::read(&word).unwrap().starts_with(b"PK"));
        assert!(std::fs::read(&pdf_path).unwrap().starts_with(b"%PDF"));
        let json = docx_json(&word);
        assert!(json.contains("Teilnehmende") && json.contains("Anna (") && json.contains("Vereinsheim"));
        assert!(json.contains("14:00 – 14:00 Uhr"));
        assert!(json.contains("Heading1") && !json.contains("##"));
        if std::env::var("TRANSCRIBER_KEEP").is_err() {
            let _ = (std::fs::remove_file(word), std::fs::remove_file(pdf_path));
        }
    }
}
