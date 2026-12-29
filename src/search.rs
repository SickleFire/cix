use std::path::Path;
use tantivy::query::{PhrasePrefixQuery, Query, QueryParser, RegexQuery, TermQuery};
use tantivy::schema::{Field, IndexRecordOption};
use tantivy::{Index, Term};

// Keep the original absolute path and TEXT fields, so existing indexes still work.
pub fn parse<'a>(
    index: &Index,
    root: &Path,
    path: Field,
    content: Field,
    input: &'a str,
) -> tantivy::Result<(Box<dyn Query>, Option<&'a str>)> {
    let invalid = || tantivy::TantivyError::InvalidArgument("empty search value".into());
    let input = input.trim();
    if let Some(value) = input.strip_prefix("path:") {
        let value = unquote(value);
        if value.is_empty() {
            return Err(invalid());
        }
        let full = root.join(
            Path::new(value)
                .components()
                .collect::<std::path::PathBuf>(),
        );
        let term = Term::from_field_text(path, &full.to_string_lossy());
        return Ok((
            Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
            None,
        ));
    }
    if let Some(value) = input
        .strip_prefix("file:")
        .or_else(|| input.strip_prefix("file_name:"))
    {
        let name = unquote(value);
        if name.is_empty() || name.contains(['/', '\\']) {
            return Err(tantivy::TantivyError::InvalidArgument(
                "expected a file name".into(),
            ));
        }
        let pattern = format!(r".*[/\\]{}", regex::escape(name));
        return Ok((Box::new(RegexQuery::from_pattern(&pattern, path)?), None));
    }

    let value = input
        .strip_prefix("contents:")
        .or_else(|| input.strip_prefix("content:"))
        .unwrap_or(input);
    if value.is_empty() {
        return Err(invalid());
    }
    // A code identifier may span multiple indexed tokens (stack_trace -> stack, trace).
    if let Some(prefix) = value.strip_suffix('*')
        && !prefix.is_empty()
        && prefix.chars().all(|c| c.is_alphanumeric() || c == '_')
    {
        let mut analyzer = index.tokenizer_for_field(content)?;
        let mut stream = analyzer.token_stream(prefix);
        let mut terms = Vec::new();
        while stream.advance() {
            terms.push(Term::from_field_text(content, &stream.token().text));
        }
        if terms.is_empty() {
            return Err(invalid());
        }
        return Ok((Box::new(PhrasePrefixQuery::new(terms)), Some(prefix)));
    }

    let parser = QueryParser::for_index(index, vec![content]);
    Ok((parser.parse_query(value)?, Some(unquote(value))))
}

fn unquote(value: &str) -> &str {
    value
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tantivy::{
        collector::Count,
        doc,
        schema::{STRING, Schema, TEXT},
    };

    #[test]
    fn search_indexed_paths_and_contents() -> tantivy::Result<()> {
        let mut builder = Schema::builder();
        let path = builder.add_text_field("path", STRING);
        let content = builder.add_text_field("content", TEXT);
        let index = Index::create_in_ram(builder.build());
        let root = Path::new("workspace");
        let mut writer = index.writer_with_num_threads(1, 15_000_000)?;
        for (file, source) in [
            ("src/main.rs", "pub fn stack_trace()"),
            ("other/main.rs", "pub helper fn stack_other"),
            ("Cargo.toml", "stack"),
            ("CargoXtoml", "trace"),
        ] {
            let full = root.join(Path::new(file).components().collect::<std::path::PathBuf>());
            writer
                .add_document(doc!(path => full.to_string_lossy().as_ref(), content => source))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        for (text, expected) in [
            ("file:Cargo.toml", 1),
            ("file_name:main.rs", 2),
            ("path:src/main.rs", 1),
            ("path:main.rs", 0),
            ("contents:pub", 2),
            ("content:helper", 1),
            ("\"pub fn\"", 1),
            ("stack_tr*", 1),
            ("contents:hel*", 1),
            ("stack", 3),
        ] {
            let (query, _) = parse(&index, root, path, content, text)?;
            assert_eq!(searcher.search(&query, &Count)?, expected, "{text}");
        }
        Ok(())
    }
}
