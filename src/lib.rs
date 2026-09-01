use std::sync::LazyLock;

use minijinja::Environment;
use minijinja_contrib::pycompat;
use serde::Serialize;
use tokenizers::{InputSequence, Tokenizer};

pub const GLM_MODEL_ID: &str = "zai-org/GLM-5.1-FP8";
pub const GLM_MODEL_REVISION: &str = "f396cf805182f4ca10fa675e1a99815b3ca384db";
pub const GLM_TOKENIZER_FILENAME: &str = "glm.json";
pub const GLM_TOKENIZER_SHA256: &str =
    "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d";
pub const GLM_CHAT_TEMPLATE_FILENAME: &str = "glm_5_1_chat_template.jinja";
pub const GLM_CHAT_TEMPLATE_SHA256: &str =
    "7e11a0b0081fb7ebb2280f8ac320a2c3816201a792241ee77c9f9bdf26d779cf";
pub const GLM_MODEL_MAX_LENGTH: usize = 202_752;
pub const QWEN38_MODEL_ID: &str = "unsloth/Qwen3.8-27B";
pub const QWEN38_MODEL_REVISION: &str = "3ea932cee0a432ae86e9c7826cbe8aef52323a28";
pub const QWEN38_TOKENIZER_FILENAME: &str = "qwen3.8.json";
pub const QWEN38_TOKENIZER_SHA256: &str =
    "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3";
pub const QWEN38_CHAT_TEMPLATE_FILENAME: &str = "qwen3.8_chat_template.jinja";
pub const QWEN38_CHAT_TEMPLATE_SHA256: &str =
    "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce";
pub const QWEN38_MODEL_MAX_LENGTH: usize = 262_144;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Failed to tokenize input: {0}")]
    Tokenization(#[from] tokenizers::tokenizer::Error),
    #[error("Failed to run task on thread pool")]
    ThreadPool(#[from] async_threadpool::Error),
    #[error("Failed to render chat template: {0}")]
    Template(#[from] minijinja::Error),
}

static GLM_TOKENIZER: LazyLock<Tokenizer> =
    LazyLock::new(|| Tokenizer::from_bytes(include_bytes!("../glm.json")).unwrap());

static GLM_CHAT_TEMPLATE: &str = include_str!("../glm_5_1_chat_template.jinja");
static QWEN38_TOKENIZER: LazyLock<Tokenizer> =
    LazyLock::new(|| Tokenizer::from_bytes(include_bytes!("../qwen3.8.json")).unwrap());
static QWEN38_CHAT_TEMPLATE: &str = include_str!("../qwen3.8_chat_template.jinja");

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
pub struct TokenizerIdentity {
    pub model_id: &'static str,
    pub model_revision: &'static str,
    pub tokenizer_filename: &'static str,
    pub tokenizer_sha256: &'static str,
    pub chat_template_filename: &'static str,
    pub chat_template_sha256: &'static str,
    pub model_max_length: usize,
}

pub fn glm_tokenizer_identity() -> TokenizerIdentity {
    TokenizerIdentity {
        model_id: GLM_MODEL_ID,
        model_revision: GLM_MODEL_REVISION,
        tokenizer_filename: GLM_TOKENIZER_FILENAME,
        tokenizer_sha256: GLM_TOKENIZER_SHA256,
        chat_template_filename: GLM_CHAT_TEMPLATE_FILENAME,
        chat_template_sha256: GLM_CHAT_TEMPLATE_SHA256,
        model_max_length: GLM_MODEL_MAX_LENGTH,
    }
}

pub fn qwen38_tokenizer_identity() -> TokenizerIdentity {
    TokenizerIdentity {
        model_id: QWEN38_MODEL_ID,
        model_revision: QWEN38_MODEL_REVISION,
        tokenizer_filename: QWEN38_TOKENIZER_FILENAME,
        tokenizer_sha256: QWEN38_TOKENIZER_SHA256,
        chat_template_filename: QWEN38_CHAT_TEMPLATE_FILENAME,
        chat_template_sha256: QWEN38_CHAT_TEMPLATE_SHA256,
        model_max_length: QWEN38_MODEL_MAX_LENGTH,
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct ChatTemplateOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub clear_thinking: Option<bool>,
}

#[derive(Serialize)]
struct ChatTemplateContext {
    messages: Vec<ChatMessage>,
    add_generation_prompt: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    clear_thinking: Option<bool>,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            clear_thinking: None,
        }
    }
}

/// A message for tokenization with chat template applied
#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    fn new(role: &'static str, content: String) -> Self {
        Self {
            role: role.into(),
            content,
        }
    }

    pub fn system(content: String) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: String) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: String) -> Self {
        Self::new("assistant", content)
    }

    pub fn tool(content: String) -> Self {
        Self::new("tool", content)
    }
}

/// Tokenize raw text per GLM (without chat template)
pub async fn glm<'a, E: Into<InputSequence<'a>> + Send + 'static>(
    input: E,
) -> Result<usize, Error> {
    Ok(glm_token_ids(input).await?.len())
}

/// Tokenize raw text per GLM and return token ids.
pub async fn glm_token_ids<'a, E: Into<InputSequence<'a>> + Send + 'static>(
    input: E,
) -> Result<Vec<u32>, Error> {
    async_threadpool::run(|| {
        Ok(GLM_TOKENIZER
            .encode(input.into(), false)?
            .get_ids()
            .to_vec())
    })
    .await?
}

/// Tokenize messages (with GLM chat template)
pub async fn glm_chat(messages: Vec<ChatMessage>) -> Result<usize, Error> {
    glm_chat_with_options(messages, ChatTemplateOptions::default()).await
}

/// Tokenize messages with explicit GLM chat template options.
pub async fn glm_chat_with_options(
    messages: Vec<ChatMessage>,
    options: ChatTemplateOptions,
) -> Result<usize, Error> {
    Ok(glm_chat_token_ids_with_options(messages, options)
        .await?
        .len())
}

/// Tokenize messages with the default GLM chat template options and return token ids.
pub async fn glm_chat_token_ids(messages: Vec<ChatMessage>) -> Result<Vec<u32>, Error> {
    glm_chat_token_ids_with_options(messages, ChatTemplateOptions::default()).await
}

/// Tokenize messages with explicit GLM chat template options and return token ids.
pub async fn glm_chat_token_ids_with_options(
    messages: Vec<ChatMessage>,
    options: ChatTemplateOptions,
) -> Result<Vec<u32>, Error> {
    async_threadpool::run(move || {
        let mut env = Environment::new();
        // add support for jinja/python methods like strip
        env.set_unknown_method_callback(pycompat::unknown_method_callback);
        env.add_template("chat", GLM_CHAT_TEMPLATE)?;
        let tmpl = env.get_template("chat")?;

        let formatted = tmpl.render(ChatTemplateContext {
            messages,
            add_generation_prompt: options.add_generation_prompt,
            enable_thinking: options.enable_thinking,
            clear_thinking: options.clear_thinking,
        })?;

        Ok(GLM_TOKENIZER.encode(formatted, false)?.get_ids().to_vec())
    })
    .await?
}

/// Tokenize messages with the Qwen3.8 chat template and return token IDs.
pub async fn qwen38_chat_token_ids(messages: Vec<ChatMessage>) -> Result<Vec<u32>, Error> {
    async_threadpool::run(move || {
        let mut env = Environment::new();
        env.set_unknown_method_callback(pycompat::unknown_method_callback);
        env.add_template("chat", QWEN38_CHAT_TEMPLATE)?;
        let tmpl = env.get_template("chat")?;

        let formatted = tmpl.render(ChatTemplateContext {
            messages,
            add_generation_prompt: true,
            enable_thinking: None,
            clear_thinking: None,
        })?;

        Ok(QWEN38_TOKENIZER
            .encode(formatted, false)?
            .get_ids()
            .to_vec())
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialization() {
        LazyLock::force(&GLM_TOKENIZER);
    }

    #[test]
    fn identity_tracks_glm_5_1_assets() {
        let identity = glm_tokenizer_identity();
        assert_eq!(identity.model_id, "zai-org/GLM-5.1-FP8");
        assert_eq!(
            identity.model_revision,
            "f396cf805182f4ca10fa675e1a99815b3ca384db"
        );
        assert_eq!(
            identity.chat_template_filename,
            "glm_5_1_chat_template.jinja"
        );
        assert_eq!(identity.model_max_length, 202_752);
    }

    #[tokio::test]
    async fn test_glm() {
        let input = "Hello, world!";
        let result = glm(input).await.unwrap();
        assert!(result > 0);
    }

    #[tokio::test]
    async fn test_glm_token_ids_match_count() {
        let input = "Hello, world!";
        let count = glm(input).await.unwrap();
        let ids = glm_token_ids(input).await.unwrap();
        assert_eq!(ids.len(), count);
    }

    #[tokio::test]
    async fn test_glm_chat() {
        let messages = vec![ChatMessage::user("Hello, world!".to_owned())];
        let result = glm_chat(messages).await.unwrap();
        // Should be more than raw tokenization due to template tokens
        assert!(result > 4);
    }

    #[tokio::test]
    async fn test_glm_chat_token_ids_match_count() {
        let messages = vec![ChatMessage::user("Hello, world!".to_owned())];
        let count = glm_chat(messages.clone()).await.unwrap();
        let ids = glm_chat_token_ids(messages).await.unwrap();
        assert_eq!(ids.len(), count);
    }

    #[tokio::test]
    async fn test_glm_chat_vs_raw() {
        let content = "Hello, world!";
        let raw_tokens = glm(content).await.unwrap();
        let chat_tokens = glm_chat(vec![ChatMessage::user(content.into())])
            .await
            .unwrap();

        println!("Raw tokens: {raw_tokens}, Chat tokens: {chat_tokens}");
        assert!(chat_tokens > raw_tokens);
    }

    #[tokio::test]
    async fn test_glm_chat_with_template_options() {
        let messages = vec![ChatMessage::user("Hello!".to_owned())];
        let result = glm_chat_with_options(
            messages,
            ChatTemplateOptions {
                enable_thinking: Some(false),
                ..ChatTemplateOptions::default()
            },
        )
        .await
        .unwrap();
        assert!(result > 0);
    }

    #[tokio::test]
    async fn test_glm_chat_with_assistant() {
        let messages = vec![
            ChatMessage::user("Hello!".to_owned()),
            ChatMessage::assistant("Hi there!".to_owned()),
        ];
        let result = glm_chat(messages).await.unwrap();
        assert!(result > 0);
    }

    #[tokio::test]
    async fn qwen38_chat_uses_pinned_assets() {
        let identity = qwen38_tokenizer_identity();
        assert_eq!(identity.model_id, "unsloth/Qwen3.8-27B");
        assert_eq!(
            identity.model_revision,
            "3ea932cee0a432ae86e9c7826cbe8aef52323a28"
        );

        let ids = qwen38_chat_token_ids(vec![ChatMessage::user("Hello, world!".to_owned())])
            .await
            .unwrap();
        assert_eq!(
            ids,
            vec![
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683,
                15060, 1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321,
                60445, 55404, 11, 27224, 11, 321, 30246, 303, 279, 1534, 4087, 13, 248046, 198,
                248045, 846, 198, 9419, 11, 1814, 0, 248046, 198, 248045, 74455, 198, 248068, 198,
            ]
        );
    }
}
