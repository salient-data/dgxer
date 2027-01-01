//! A thin safe layer over the CUDA driver API (`cudarc::driver::sys`).
//!
//! It covers what the engine needs and nothing more: the primary context,
//! modules loaded from an embedded fatbin, kernel launches through
//! `cuLaunchKernelEx` (with programmatic dependent launch), streams, events,
//! device and pinned host buffers, and stream-captured graphs.
//!
//! Every handle keeps an `Arc<Context>`, so the context outlives everything
//! allocated in it. Each object binds its context before a driver call that
//! needs one, so handles may be used from any thread.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;

pub use cudarc::driver::sys;
use sys::{CUresult, CUstream};

pub mod memtrace;

/// A failed driver call: the function name and its `CUresult`.
#[derive(Debug, thiserror::Error)]
#[error("{call} failed: {name} ({code})")]
pub struct Error {
    pub call: &'static str,
    pub code: i32,
    pub name: String,
}

pub type Result<T> = std::result::Result<T, Error>;

fn check(call: &'static str, r: CUresult) -> Result<()> {
    if r == CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let mut s: *const std::ffi::c_char = ptr::null();
    // SAFETY: cuGetErrorName writes a pointer to a static string or leaves it null.
    let name = unsafe {
        if sys::cuGetErrorName(r, &mut s) == CUresult::CUDA_SUCCESS && !s.is_null() {
            CStr::from_ptr(s).to_string_lossy().into_owned()
        } else {
            "unknown".into()
        }
    };
    Err(Error { call, code: r as i32, name })
}

macro_rules! cu {
    ($f:ident($($a:expr),* $(,)?)) => {
        // SAFETY: arguments are valid handles or pointers owned by the caller.
        check(stringify!($f), unsafe { sys::$f($($a),*) })
    };
}

/// The device's primary context, retained for the lifetime of this value.
pub struct Context {
    dev: sys::CUdevice,
    ctx: sys::CUcontext,
}

// SAFETY: a CUcontext may be made current on any thread.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Initialises the driver, retains device `ordinal`'s primary context and
    /// makes it current on the calling thread.
    pub fn new(ordinal: i32) -> Result<Arc<Self>> {
        cu!(cuInit(0))?;
        let mut dev = 0;
        cu!(cuDeviceGet(&mut dev, ordinal))?;
        let mut ctx = ptr::null_mut();
        cu!(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
        let c = Arc::new(Self { dev, ctx });
        c.bind()?;
        Ok(c)
    }

    /// Makes this context current on the calling thread.
    pub fn bind(&self) -> Result<()> {
        cu!(cuCtxSetCurrent(self.ctx))
    }

    /// `cuMemGetInfo`: (free, total) bytes as the driver reports them. On GB10 unified memory this is the driver's
    /// view of system memory, not a separate device pool; trace lines label it `cu_free`.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        cu!(cuMemGetInfo_v2(&mut free, &mut total))?;
        Ok((free, total))
    }

    pub fn attribute(&self, attr: sys::CUdevice_attribute) -> Result<i32> {
        let mut v = 0;
        cu!(cuDeviceGetAttribute(&mut v, attr, self.dev))?;
        Ok(v)
    }

    pub fn sm_count(&self) -> Result<u32> {
        Ok(self.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32)
    }

    /// (major, minor) compute capability; GB10 reports (12, 1).
    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        use sys::CUdevice_attribute::*;
        Ok((
            self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    pub fn synchronize(&self) -> Result<()> {
        self.bind()?;
        cu!(cuCtxSynchronize())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: balances the retain in `new`.
        unsafe { sys::cuDevicePrimaryCtxRelease_v2(self.dev) };
    }
}

/// A loaded module (one fatbin image).
pub struct Module {
    ctx: Arc<Context>,
    m: sys::CUmodule,
    image: usize,
}

unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    /// Loads a fatbin, cubin or PTX image. The image must stay valid only for
    /// the duration of this call.
    pub fn load(ctx: &Arc<Context>, image: &[u8]) -> Result<Arc<Self>> {
        ctx.bind()?;
        let mut m = ptr::null_mut();
        cu!(cuModuleLoadData(&mut m, image.as_ptr().cast()))?;
        Ok(Arc::new(Self { ctx: ctx.clone(), m, image: image.as_ptr() as usize }))
    }

    /// The address of the image this module was loaded from: which of the program's embedded images it is
    /// (`dgx_kernels::module_of`). Never dereferenced; only meaningful for a static image.
    pub fn image(&self) -> usize {
        self.image
    }

    /// Resolves an `extern "C"` kernel by name.
    pub fn function(self: &Arc<Self>, name: &CStr) -> Result<Function> {
        let mut f = ptr::null_mut();
        cu!(cuModuleGetFunction(&mut f, self.m, name.as_ptr()))?;
        Ok(Function { module: self.clone(), f })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        let _ = self.ctx.bind();
        // SAFETY: the module was loaded by `load` and no Function outlives it.
        unsafe { sys::cuModuleUnload(self.m) };
    }
}

/// A kernel handle. Keeps its module loaded.
#[derive(Clone)]
pub struct Function {
    module: Arc<Module>,
    f: sys::CUfunction,
}

unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Function {
    /// Allows up to `bytes` of dynamic shared memory per block (above the 48 KB default).
    pub fn set_max_dynamic_shared_mem(&self, bytes: u32) -> Result<()> {
        cu!(cuFuncSetAttribute(
            self.f,
            sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes as i32
        ))
    }

    pub fn raw(&self) -> sys::CUfunction {
        self.f
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.module.ctx
    }
}

/// Grid, block and launch attributes for one kernel launch.
#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub shared_mem_bytes: u32,
    /// Programmatic dependent launch: this kernel may start before the
    /// previous kernel in the stream finishes. The kernel must execute
    /// `griddepcontrol.wait` before it reads anything that kernel writes.
    pub pdl: bool,
}

impl LaunchConfig {
    pub fn linear(grid: u32, block: u32) -> Self {
        Self { grid: (grid, 1, 1), block: (block, 1, 1), shared_mem_bytes: 0, pdl: false }
    }

    pub fn with_pdl(mut self, pdl: bool) -> Self {
        self.pdl = pdl;
        self
    }
}

/// Builds the kernel parameter array for [`Stream::launch`]: one pointer to
/// each argument, in declaration order. The arguments must be `Copy` values
/// whose layout matches the kernel's C parameter types exactly.
#[macro_export]
macro_rules! args {
    ($($a:expr),* $(,)?) => {
        [$(&$a as *const _ as *mut ::std::ffi::c_void),*]
    };
}

/// `stream.launch(f, cfg, &mut args![a, ..])`, with one more parameter `extra` after the others when `on`. The
/// two parameter lists differ in length, so this is two launches behind one branch; with `on` a constant (a
/// model's kernel signature, e.g. the Qwen4 row-scale pointer, kernels/shapes.cuh DGX_RS_PARAM) the other
/// launch compiles out. Must be used in an `unsafe` context, as `launch` is.
#[macro_export]
macro_rules! launch_plus {
    ($s:expr, $f:expr, $cfg:expr, $on:expr, $extra:expr; $($a:expr),* $(,)?) => {
        if $on {
            $s.launch($f, $cfg, &mut $crate::args![$($a,)* $extra])
        } else {
            $s.launch($f, $cfg, &mut $crate::args![$($a),*])
        }
    };
}

/// The comparison of [`Stream::wait_value32`]. `Geq` treats the word as a
/// wrapping counter: it passes when `(int32_t)(*addr - value) >= 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitCond {
    Geq,
    Eq,
    /// Passes when `*addr & value != 0`.
    And,
    /// Passes when `!(*addr | value) != 0`.
    Nor,
}

/// A non-blocking stream.
pub struct Stream {
    ctx: Arc<Context>,
    s: CUstream,
}

unsafe impl Send for Stream {}

impl Stream {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        ctx.bind()?;
        let mut s = ptr::null_mut();
        cu!(cuStreamCreate(&mut s, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32))?;
        Ok(Self { ctx: ctx.clone(), s })
    }

    pub fn raw(&self) -> CUstream {
        self.s
    }

    pub fn synchronize(&self) -> Result<()> {
        cu!(cuStreamSynchronize(self.s))
    }

    /// Whether all the work queued on the stream so far has completed, without waiting.
    pub fn query(&self) -> Result<bool> {
        // SAFETY: a live stream.
        match unsafe { sys::cuStreamQuery(self.s) } {
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            rc => check("cuStreamQuery", rc).map(|_| true),
        }
    }

    /// Launches `f` with `cuLaunchKernelEx`.
    ///
    /// # Safety
    /// `params` must hold one pointer per kernel parameter, each pointing to a
    /// value of exactly that parameter's type (see [`args!`]), and every device
    /// pointer passed must stay valid until the kernel completes.
    pub unsafe fn launch(&self, f: &Function, cfg: &LaunchConfig, params: &mut [*mut c_void]) -> Result<()> {
        // SAFETY: CUlaunchAttribute is plain old data; zero is a valid bit pattern.
        let mut attrs: [sys::CUlaunchAttribute; 1] = unsafe { std::mem::zeroed() };
        let mut n_attrs = 0;
        if cfg.pdl {
            attrs[0].id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            attrs[0].value.programmaticStreamSerializationAllowed = 1;
            n_attrs = 1;
        }
        let config = sys::CUlaunchConfig {
            gridDimX: cfg.grid.0,
            gridDimY: cfg.grid.1,
            gridDimZ: cfg.grid.2,
            blockDimX: cfg.block.0,
            blockDimY: cfg.block.1,
            blockDimZ: cfg.block.2,
            sharedMemBytes: cfg.shared_mem_bytes,
            hStream: self.s,
            attrs: attrs.as_mut_ptr(),
            numAttrs: n_attrs,
        };
        self.ctx.bind()?;
        cu!(cuLaunchKernelEx(&config, f.f, params.as_mut_ptr(), ptr::null_mut()))
    }

    /// Blocks the stream until the 32-bit word at device address `addr` meets
    /// `cond` against `value` (`cuStreamWaitValue32`). Captured into a graph
    /// as a memop node. `addr` may be a [`HostBuffer`]'s device address: the
    /// way a host thread releases work that a graph is waiting on.
    pub fn wait_value32(&self, addr: sys::CUdeviceptr, value: u32, cond: WaitCond) -> Result<()> {
        use sys::CUstreamWaitValue_flags::*;
        let flags = match cond {
            WaitCond::Geq => CU_STREAM_WAIT_VALUE_GEQ,
            WaitCond::Eq => CU_STREAM_WAIT_VALUE_EQ,
            WaitCond::And => CU_STREAM_WAIT_VALUE_AND,
            WaitCond::Nor => CU_STREAM_WAIT_VALUE_NOR,
        };
        self.ctx.bind()?;
        cu!(cuStreamWaitValue32_v2(self.s, addr, value, flags as u32))
    }

    /// Starts capturing this stream's work into a graph (thread-local mode).
    pub fn begin_capture(&self) -> Result<()> {
        cu!(cuStreamBeginCapture_v2(
            self.s,
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
        ))
    }

    /// Ends the capture started by [`begin_capture`](Self::begin_capture).
    pub fn end_capture(&self) -> Result<Graph> {
        let mut g = ptr::null_mut();
        cu!(cuStreamEndCapture(self.s, &mut g))?;
        Ok(Graph { ctx: self.ctx.clone(), g })
    }

    /// The graph this stream is capturing into and its current dependencies.
    fn capture_info(&self, call: &'static str) -> Result<(sys::CUgraph, *const sys::CUgraphNode, *const sys::CUgraphEdgeData, usize)> {
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let (mut id, mut graph) = (0u64, ptr::null_mut());
        let (mut deps, mut edges, mut n_deps): (*const sys::CUgraphNode, *const sys::CUgraphEdgeData, usize) =
            (ptr::null(), ptr::null(), 0);
        cu!(cuStreamGetCaptureInfo_v3(self.s, &mut status, &mut id, &mut graph, &mut deps, &mut edges, &mut n_deps))?;
        if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE {
            return Err(Error { call, code: -1, name: "stream is not capturing".into() });
        }
        Ok((graph, deps, edges, n_deps))
    }

    /// Whether this stream is capturing into a graph (a conditional node can
    /// only be added then).
    pub fn is_capturing(&self) -> bool {
        self.capture_info("is_capturing").is_ok()
    }

    /// While this stream is capturing: creates a conditional handle in the
    /// graph being captured. Its value starts at `default` on every launch of
    /// the graph; kernels change it with `cudaGraphSetConditional(handle,
    /// value)`, before the node (its entry value) or inside its body (the
    /// next value). Attach it to a node with [`add_conditional`](Self::add_conditional).
    pub fn conditional_handle(&self, default: u32) -> Result<CondHandle> {
        let (graph, ..) = self.capture_info("conditional_handle")?;
        let mut h: sys::CUgraphConditionalHandle = 0;
        cu!(cuGraphConditionalHandleCreate(&mut h, graph, self.ctx.ctx, default, sys::CU_GRAPH_COND_ASSIGN_DEFAULT))?;
        Ok(CondHandle(h))
    }

    /// While this stream is capturing: appends a conditional node on `handle`
    /// after the work captured so far (later captured work depends on it) and
    /// returns its body graphs: one for If and While, `n` for Switch(n). Fill
    /// a body by capturing into it on another stream
    /// ([`begin_capture_into`](Self::begin_capture_into)).
    pub fn add_conditional(&self, handle: CondHandle, kind: CondKind) -> Result<Vec<BodyGraph>> {
        let (graph, deps, edges, n_deps) = self.capture_info("add_conditional")?;
        let (ty, size) = match kind {
            CondKind::If => (sys::CUgraphConditionalNodeType::CU_GRAPH_COND_TYPE_IF, 1),
            CondKind::While => (sys::CUgraphConditionalNodeType::CU_GRAPH_COND_TYPE_WHILE, 1),
            CondKind::Switch(n) => (sys::CUgraphConditionalNodeType::CU_GRAPH_COND_TYPE_SWITCH, n),
        };
        // SAFETY: CUgraphNodeParams is plain old data; zero is a valid bit pattern.
        let mut params: sys::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        params.type_ = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_CONDITIONAL;
        params.__bindgen_anon_1.conditional =
            sys::CUDA_CONDITIONAL_NODE_PARAMS { handle: handle.0, type_: ty, size, phGraph_out: ptr::null_mut(), ctx: self.ctx.ctx };
        let mut node = ptr::null_mut();
        cu!(cuGraphAddNode_v2(&mut node, graph, deps, edges, n_deps, &mut params))?;
        // SAFETY: the driver filled phGraph_out with `size` body graphs owned by the node.
        let bodies = unsafe {
            let out = params.__bindgen_anon_1.conditional.phGraph_out;
            (0..size as usize).map(|i| BodyGraph { g: *out.add(i) }).collect::<Vec<_>>()
        };
        RECORDED.with_borrow_mut(|r| {
            if let Some(r) = r {
                r.extend(&bodies);
            }
        });
        cu!(cuStreamUpdateCaptureDependencies_v2(
            self.s,
            &mut node,
            ptr::null(),
            1,
            sys::CUstreamUpdateCaptureDependencies_flags::CU_STREAM_SET_CAPTURE_DEPENDENCIES as u32
        ))?;
        Ok(bodies)
    }

    /// Starts capturing this stream's work into `body` (a conditional node's
    /// body graph); finish with [`end_capture_into`](Self::end_capture_into).
    pub fn begin_capture_into(&self, body: &BodyGraph) -> Result<()> {
        cu!(cuStreamBeginCaptureToGraph(
            self.s,
            body.g,
            ptr::null(),
            ptr::null(),
            0,
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
        ))
    }

    /// Ends a capture started by [`begin_capture_into`](Self::begin_capture_into).
    pub fn end_capture_into(&self) -> Result<()> {
        let mut g = ptr::null_mut();
        cu!(cuStreamEndCapture(self.s, &mut g))
    }
}

thread_local! {
    static RECORDED: std::cell::RefCell<Option<Vec<BodyGraph>>> = const { std::cell::RefCell::new(None) };
}

/// For tests: runs `capture` and gives its graph with the bodies of all conditional nodes added meanwhile on this thread, in that
/// order. The driver has no call that lists the bodies of a finished graph before CUDA 13.2. They live as long as the graph.
pub fn with_bodies(capture: impl FnOnce() -> Result<Graph>) -> Result<(Graph, Vec<BodyGraph>)> {
    RECORDED.set(Some(Vec::new()));
    let g = capture();
    let bodies = RECORDED.take().unwrap_or_default();
    Ok((g?, bodies))
}

/// The type of a conditional graph node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondKind {
    /// Runs its body once if the value is non-zero.
    If,
    /// Runs its body while the value is non-zero (checked before each pass).
    While,
    /// Runs body `value` of `n` (none if value >= n).
    Switch(u32),
}

/// A conditional node's handle, passed to kernels as a `u64`
/// (`cudaGraphConditionalHandle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CondHandle(pub sys::CUgraphConditionalHandle);

/// A body graph of a conditional node. Its parent graph owns it.
#[derive(Debug, Clone, Copy)]
pub struct BodyGraph {
    g: sys::CUgraph,
}

impl BodyGraph {
    /// Nodes captured into the body so far.
    pub fn node_count(&self) -> Result<usize> {
        let mut n = 0;
        cu!(cuGraphGetNodes(self.g, ptr::null_mut(), &mut n))?;
        Ok(n)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.ctx.bind();
        unsafe { sys::cuStreamDestroy_v2(self.s) };
    }
}

/// A timing event.
pub struct Event {
    ctx: Arc<Context>,
    e: sys::CUevent,
}

unsafe impl Send for Event {}

impl Event {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        ctx.bind()?;
        let mut e = ptr::null_mut();
        cu!(cuEventCreate(&mut e, sys::CUevent_flags::CU_EVENT_DEFAULT as u32))?;
        Ok(Self { ctx: ctx.clone(), e })
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        cu!(cuEventRecord(self.e, stream.s))
    }

    pub fn synchronize(&self) -> Result<()> {
        cu!(cuEventSynchronize(self.e))
    }

    /// Whether the work before the last [`record`](Self::record) has completed,
    /// without waiting.
    pub fn query(&self) -> Result<bool> {
        // SAFETY: a live event.
        match unsafe { sys::cuEventQuery(self.e) } {
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            rc => check("cuEventQuery", rc).map(|_| true),
        }
    }

    /// Milliseconds from `start` to `self`; both must have completed.
    pub fn elapsed_ms_since(&self, start: &Event) -> Result<f32> {
        let mut ms = 0.0f32;
        cu!(cuEventElapsedTime_v2(&mut ms, start.e, self.e))?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        let _ = self.ctx.bind();
        unsafe { sys::cuEventDestroy_v2(self.e) };
    }
}

/// Device memory from `cuMemAlloc`: the only memory the engine streams
/// weights from (240+ GB/s on GB10). Not coherent with CPU or I/O writes.
pub struct DeviceBuffer<T: Copy> {
    ctx: Arc<Context>,
    ptr: sys::CUdeviceptr,
    len: usize,
    _t: PhantomData<T>,
}

unsafe impl<T: Copy> Send for DeviceBuffer<T> {}
unsafe impl<T: Copy> Sync for DeviceBuffer<T> {}

impl<T: Copy> DeviceBuffer<T> {
    /// Allocates `len` elements, uninitialised. With `DGX_MEM_TRACE=1` the block is recorded against the caller's
    /// line ([`memtrace`]).
    #[track_caller]
    pub fn alloc(ctx: &Arc<Context>, len: usize) -> Result<Self> {
        let at = std::panic::Location::caller();
        ctx.bind()?;
        let mut ptr = 0;
        let bytes = (len * size_of::<T>()).max(1);
        cu!(cuMemAlloc_v2(&mut ptr, bytes))?;
        if memtrace::enabled() {
            memtrace::global().alloc(memtrace::Kind::Device, ptr as u64, bytes as u64, at);
        }
        Ok(Self { ctx: ctx.clone(), ptr, len, _t: PhantomData })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    /// The device address, for kernel arguments.
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }

    /// Sets every byte to `value` (synchronous).
    pub fn memset_u8(&mut self, value: u8) -> Result<()> {
        self.ctx.bind()?;
        cu!(cuMemsetD8_v2(self.ptr, value, self.bytes()))?;
        // Same ordering hazard as `copy_from_host`: complete before returning.
        sync_legacy_stream()
    }

    /// Copies `src` to the start of the buffer (synchronous).
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        assert!(src.len() <= self.len);
        self.ctx.bind()?;
        cu!(cuMemcpyHtoD_v2(self.ptr, src.as_ptr().cast(), size_of_val(src)))?;
        // From pageable memory, cuMemcpyHtoD may return once the source is
        // staged, before the DMA lands, and it is ordered only with the legacy
        // stream. Engine streams are non-blocking, so the copy must be complete
        // before this returns or a kernel launched next can read stale data.
        sync_legacy_stream()
    }

    /// Copies the start of the buffer into `dst` (synchronous).
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<()> {
        assert!(dst.len() <= self.len);
        self.ctx.bind()?;
        cu!(cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), self.ptr, size_of_val(dst)))
    }

    /// Copies elements `[off, off + dst.len())` into `dst` (synchronous).
    pub fn copy_range_to_host(&self, off: usize, dst: &mut [T]) -> Result<()> {
        assert!(off + dst.len() <= self.len);
        self.ctx.bind()?;
        cu!(cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), self.ptr + (off * size_of::<T>()) as u64, size_of_val(dst)))
    }

    pub fn to_vec(&self) -> Result<Vec<T>> {
        let mut v = Vec::<T>::with_capacity(self.len);
        self.ctx.bind()?;
        cu!(cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), self.ptr, self.bytes()))?;
        // SAFETY: the copy initialised all `len` elements.
        unsafe { v.set_len(self.len) };
        Ok(v)
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if memtrace::enabled() {
            memtrace::global().free(memtrace::Kind::Device, self.ptr as u64);
        }
        let _ = self.ctx.bind();
        unsafe { sys::cuMemFree_v2(self.ptr) };
    }
}

/// Pinned host memory from `cuMemHostAlloc(PORTABLE | DEVICEMAP)`: written by
/// the CPU or by NVMe, read by kernels through [`device_ptr`](Self::device_ptr).
/// Zero-initialised.
pub struct HostBuffer<T: Copy> {
    ctx: Arc<Context>,
    host: *mut T,
    dev: sys::CUdeviceptr,
    len: usize,
}

unsafe impl<T: Copy> Send for HostBuffer<T> {}
unsafe impl<T: Copy> Sync for HostBuffer<T> {}

impl<T: Copy> HostBuffer<T> {
    #[track_caller]
    pub fn alloc_zeroed(ctx: &Arc<Context>, len: usize) -> Result<Self> {
        let at = std::panic::Location::caller();
        ctx.bind()?;
        let bytes = (len * size_of::<T>()).max(1);
        let mut host = ptr::null_mut();
        cu!(cuMemHostAlloc(&mut host, bytes, sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP))?;
        if memtrace::enabled() {
            memtrace::global().alloc(memtrace::Kind::Host, host as u64, bytes as u64, at);
        }
        // SAFETY: fresh allocation of `bytes` bytes.
        unsafe { ptr::write_bytes(host.cast::<u8>(), 0, bytes) };
        let mut dev = 0;
        cu!(cuMemHostGetDevicePointer_v2(&mut dev, host, 0))?;
        Ok(Self { ctx: ctx.clone(), host: host.cast(), dev, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.dev
    }

    /// The address of element `i`, for an element that a kernel may write while the host looks at it. It comes from the
    /// allocation and not from a reference, so an atomic may stand on it.
    pub fn entry_ptr(&self, i: usize) -> *mut T {
        assert!(i < self.len, "element {i} of {}", self.len);
        // SAFETY: inside the allocation, as just checked.
        unsafe { self.host.add(i) }
    }

    /// The host view. Reading it while a kernel writes the same bytes is a
    /// data race at the hardware level; synchronise first.
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `host` is a live allocation of `len` initialised elements.
        unsafe { std::slice::from_raw_parts(self.host, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as above, and `&mut self` excludes other host views.
        unsafe { std::slice::from_raw_parts_mut(self.host, self.len) }
    }
}

impl<T: Copy> Drop for HostBuffer<T> {
    fn drop(&mut self) {
        if memtrace::enabled() {
            memtrace::global().free(memtrace::Kind::Host, self.host as u64);
        }
        let _ = self.ctx.bind();
        unsafe { sys::cuMemFreeHost(self.host.cast()) };
    }
}

/// A captured graph, not yet instantiated.
pub struct Graph {
    ctx: Arc<Context>,
    g: sys::CUgraph,
}

unsafe impl Send for Graph {}

impl Graph {
    pub fn node_count(&self) -> Result<usize> {
        let mut n = 0;
        cu!(cuGraphGetNodes(self.g, ptr::null_mut(), &mut n))?;
        Ok(n)
    }

    pub fn instantiate(&self) -> Result<GraphExec> {
        self.ctx.bind()?;
        let mut e = ptr::null_mut();
        cu!(cuGraphInstantiateWithFlags(&mut e, self.g, 0))?;
        Ok(GraphExec { ctx: self.ctx.clone(), e })
    }

    pub fn raw(&self) -> sys::CUgraph {
        self.g
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        let _ = self.ctx.bind();
        unsafe { sys::cuGraphDestroy(self.g) };
    }
}

/// An executable graph.
pub struct GraphExec {
    ctx: Arc<Context>,
    e: sys::CUgraphExec,
}

impl GraphExec {
    pub fn raw(&self) -> sys::CUgraphExec {
        self.e
    }

    /// Uploads the graph's device data on `stream` and waits. A large graph with
    /// conditional nodes whose first launch has to upload it can block that
    /// launch indefinitely on driver 580 (seen with the speculative round
    /// graphs); uploading first avoids it.
    pub fn upload(&self, stream: &Stream) -> Result<()> {
        self.ctx.bind()?;
        cu!(cuGraphUpload(self.e, stream.raw()))?;
        stream.synchronize()
    }
}

unsafe impl Send for GraphExec {}

impl GraphExec {
    /// Updates this executable graph in place to `graph`, which must have the
    /// same topology (cuGraphExecUpdate). Returns false, leaving this graph
    /// as it was, if the driver refuses the update.
    pub fn update(&self, graph: &Graph) -> Result<bool> {
        // SAFETY: plain old data.
        let mut info: sys::CUgraphExecUpdateResultInfo = unsafe { std::mem::zeroed() };
        let r = unsafe { sys::cuGraphExecUpdate_v2(self.e, graph.g, &mut info) };
        if r == sys::CUresult::CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE {
            return Ok(false);
        }
        check("cuGraphExecUpdate", r)?;
        Ok(true)
    }

    pub fn launch(&self, stream: &Stream) -> Result<()> {
        cu!(cuGraphLaunch(self.e, stream.s))
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        let _ = self.ctx.bind();
        unsafe { sys::cuGraphExecDestroy(self.e) };
    }
}

/// Waits for the legacy default stream, where the synchronous copy and memset
/// calls run. A context-wide synchronize would be illegal while another thread
/// is capturing a graph: it fails or crashes inside the driver.
fn sync_legacy_stream() -> Result<()> {
    // CU_STREAM_LEGACY is the handle value 0x1 in cuda.h.
    let legacy = 0x1usize as sys::CUstream;
    cu!(cuStreamSynchronize(legacy))
}
