//! Python bindings exposing the pretokenizer directly (an iterator over one
//! document's pretokens and a parallel pretoken-count function) — used for
//! inspection and tests, not by the encode path.

use crate::pretokenize;
use crate::pretokenize::fast::mask::MaskState;
use crate::pretokenize::fast::r50k::R50kScheme;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyclass]
pub(crate) struct PretokenizerIter {
    /// The r50k walker over `bytes`, kept across `__next__` calls (each one
    /// re-borrows the buffer): its state holds more than the position, and
    /// rebuilding it at each token would forget the scalar-only fallback
    /// after ill-formed UTF-8.
    state: MaskState,
    bytes: Py<PyBytes>,
}

#[pymethods]
impl PretokenizerIter {
    fn __iter__<'py>(slf: PyRef<'py, Self>) -> PyRef<'py, PretokenizerIter> {
        slf
    }

    fn __next__<'py>(&'py mut self, py: Python<'py>) -> Option<&'py [u8]> {
        let bytes: &'py [u8] = self.bytes.as_bytes(py);
        let (start, end) = self.state.next_span::<R50kScheme>(bytes)?;
        Some(&bytes[start..end])
    }
}

/// The pretokenization scheme a loader was given by name, for the sources
/// whose format carries no split regex (tiktoken rank files).
pub(crate) fn pretokenizer_scheme(name: &str) -> PyResult<pretokenize::PretokenizerType> {
    pretokenize::PretokenizerType::from_name(name).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unknown pretokenizer scheme {name:?}; expected one of {}",
            pretokenize::PretokenizerType::NAMES.join(", ")
        ))
    })
}

#[pyfunction]
pub(crate) fn pretokenizer<'py>(text: Bound<'py, PyBytes>) -> PyResult<PretokenizerIter> {
    Ok(PretokenizerIter {
        state: MaskState::new(text.as_bytes(), 0),
        bytes: text.into(),
    })
}

#[pyfunction]
#[pyo3(signature = (text, separator = None))]
pub(crate) fn pretokenized_counts<'py>(
    text: Bound<'py, PyBytes>,
    separator: Option<&[u8]>,
) -> PyResult<Vec<(Bound<'py, PyBytes>, usize)>> {
    let separator = separator.unwrap_or(pretokenize::DEFAULT_SEPARATOR);
    let tokens_counts = pretokenize::pretokenize_par_bytes(text.as_bytes(), separator);
    let tokens_counts = tokens_counts
        .into_iter()
        .map(|(k, v)| (PyBytes::new(text.py(), k.as_ref()), v))
        .collect::<Vec<_>>();
    Ok(tokens_counts)
}
