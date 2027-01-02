//! Node.js binding: Strata runs inside the Node process, with no server and no network hop.
//! Node loads this same library as a native addon (`node/index.js` finds it, or copy it to
//! `strata.node`). It speaks Node-API, Node's stable C interface, without any crate or Node
//! header: the functions are looked up in the running `node` program when the module loads.
//!
//! JavaScript sees `open(dir, durable) -> id`, `call(id, method, target, body) -> "status\njson"`,
//! `callAsync(...) -> Promise<string>` (runs on Node's worker threads, so the event loop never
//! waits on a slow search) and `close(id)`. `node/index.js` turns these into the Strata API.

use crate::server::{embedded_call, embedded_close, embedded_open, Embedded};
use std::ffi::{c_char, c_void, CString};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Env = *mut c_void;
type Val = *mut c_void;
type Info = *mut c_void;
type Status = i32;
type Callback = unsafe extern "C" fn(Env, Info) -> Val;
type Execute = unsafe extern "C" fn(Env, *mut c_void);
type Complete = unsafe extern "C" fn(Env, Status, *mut c_void);

struct Api {
    create_function: unsafe extern "C" fn(Env, *const c_char, usize, Callback, *mut c_void, *mut Val) -> Status,
    set_named_property: unsafe extern "C" fn(Env, Val, *const c_char, Val) -> Status,
    get_cb_info: unsafe extern "C" fn(Env, Info, *mut usize, *mut Val, *mut Val, *mut *mut c_void) -> Status,
    get_value_string_utf8: unsafe extern "C" fn(Env, Val, *mut c_char, usize, *mut usize) -> Status,
    create_string_utf8: unsafe extern "C" fn(Env, *const c_char, usize, *mut Val) -> Status,
    get_value_double: unsafe extern "C" fn(Env, Val, *mut f64) -> Status,
    create_double: unsafe extern "C" fn(Env, f64, *mut Val) -> Status,
    throw_error: unsafe extern "C" fn(Env, *const c_char, *const c_char) -> Status,
    create_error: unsafe extern "C" fn(Env, Val, Val, *mut Val) -> Status,
    create_promise: unsafe extern "C" fn(Env, *mut *mut c_void, *mut Val) -> Status,
    resolve_deferred: unsafe extern "C" fn(Env, *mut c_void, Val) -> Status,
    reject_deferred: unsafe extern "C" fn(Env, *mut c_void, Val) -> Status,
    create_async_work: unsafe extern "C" fn(Env, Val, Val, Execute, Complete, *mut c_void, *mut *mut c_void) -> Status,
    queue_async_work: unsafe extern "C" fn(Env, *mut c_void) -> Status,
    delete_async_work: unsafe extern "C" fn(Env, *mut c_void) -> Status,
}

#[cfg(windows)]
unsafe fn symbol(name: &str) -> *mut c_void {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    GetProcAddress(GetModuleHandleW(std::ptr::null()), name.as_ptr() as *const c_char)
}

#[cfg(unix)]
unsafe fn symbol(name: &str) -> *mut c_void {
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    #[cfg(target_os = "macos")]
    let default = -2isize as *mut c_void; // RTLD_DEFAULT
    #[cfg(not(target_os = "macos"))]
    let default = null_mut(); // RTLD_DEFAULT
    dlsym(default, name.as_ptr() as *const c_char)
}

#[cfg(not(any(windows, unix)))]
unsafe fn symbol(_: &str) -> *mut c_void {
    null_mut()
}

/// Node-API, if this library was loaded by Node.
fn napi() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        macro_rules! f {
            ($name:literal) => {{
                let p = symbol(concat!($name, "\0"));
                if p.is_null() {
                    return None;
                }
                std::mem::transmute::<*mut c_void, _>(p)
            }};
        }
        Some(Api {
            create_function: f!("napi_create_function"),
            set_named_property: f!("napi_set_named_property"),
            get_cb_info: f!("napi_get_cb_info"),
            get_value_string_utf8: f!("napi_get_value_string_utf8"),
            create_string_utf8: f!("napi_create_string_utf8"),
            get_value_double: f!("napi_get_value_double"),
            create_double: f!("napi_create_double"),
            throw_error: f!("napi_throw_error"),
            create_error: f!("napi_create_error"),
            create_promise: f!("napi_create_promise"),
            resolve_deferred: f!("napi_resolve_deferred"),
            reject_deferred: f!("napi_reject_deferred"),
            create_async_work: f!("napi_create_async_work"),
            queue_async_work: f!("napi_queue_async_work"),
            delete_async_work: f!("napi_delete_async_work"),
        })
    })
    .as_ref()
}

/// Open databases; JavaScript holds an index into this list.
static DBS: Mutex<Vec<Option<Arc<Embedded>>>> = Mutex::new(Vec::new());

fn db(id: f64) -> Option<Arc<Embedded>> {
    if !(id >= 0.0 && id.fract() == 0.0) {
        return None;
    }
    DBS.lock().unwrap_or_else(|p| p.into_inner()).get(id as usize)?.clone()
}

unsafe fn args(a: &Api, env: Env, info: Info) -> [Val; 4] {
    let mut argc = 4usize;
    let mut argv = [null_mut(); 4];
    (a.get_cb_info)(env, info, &mut argc, argv.as_mut_ptr(), null_mut(), null_mut());
    argv
}

unsafe fn text(a: &Api, env: Env, v: Val) -> Option<String> {
    let mut len = 0usize;
    if (a.get_value_string_utf8)(env, v, null_mut(), 0, &mut len) != 0 {
        return None;
    }
    let mut buf = vec![0u8; len + 1];
    if (a.get_value_string_utf8)(env, v, buf.as_mut_ptr() as *mut c_char, len + 1, &mut len) != 0 {
        return None;
    }
    buf.truncate(len);
    String::from_utf8(buf).ok()
}

unsafe fn number(a: &Api, env: Env, v: Val) -> Option<f64> {
    let mut x = 0.0;
    ((a.get_value_double)(env, v, &mut x) == 0).then_some(x)
}

unsafe fn js_text(a: &Api, env: Env, s: &str) -> Val {
    let mut v = null_mut();
    (a.create_string_utf8)(env, s.as_ptr() as *const c_char, s.len(), &mut v);
    v
}

unsafe fn throw(a: &Api, env: Env, msg: &str) -> Val {
    let m = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    (a.throw_error)(env, std::ptr::null(), m.as_ptr());
    null_mut()
}

unsafe extern "C" fn js_open(env: Env, info: Info) -> Val {
    let Some(a) = napi() else { return null_mut() };
    let [dir, durable, ..] = args(a, env, info);
    let Some(dir) = text(a, env, dir) else { return throw(a, env, "open(dir, durable): dir must be text") };
    let durable = number(a, env, durable).is_some_and(|x| x != 0.0);
    match std::panic::catch_unwind(|| embedded_open(&dir, durable)) {
        Ok(Ok(e)) => {
            let mut dbs = DBS.lock().unwrap_or_else(|p| p.into_inner());
            dbs.push(Some(Arc::new(e)));
            let mut v = null_mut();
            (a.create_double)(env, (dbs.len() - 1) as f64, &mut v);
            v
        }
        Ok(Err(e)) => throw(a, env, &format!("cannot open {dir}: {e}")),
        Err(_) => throw(a, env, &format!("cannot open {dir}: internal error")),
    }
}

/// The three arguments after the database id.
unsafe fn request(a: &Api, env: Env, info: Info) -> Result<(Arc<Embedded>, String, String, String), &'static str> {
    let [id, m, t, b] = args(a, env, info);
    let (Some(id), Some(m), Some(t), Some(b)) = (number(a, env, id), text(a, env, m), text(a, env, t), text(a, env, b)) else {
        return Err("call(id, method, target, body): a number and three texts");
    };
    Ok((db(id).ok_or("this database is closed")?, m, t, b))
}

unsafe extern "C" fn js_call(env: Env, info: Info) -> Val {
    let Some(a) = napi() else { return null_mut() };
    match request(a, env, info) {
        Ok((h, m, t, b)) => js_text(a, env, &embedded_call(&h, &m, &t, &b)),
        Err(e) => throw(a, env, e),
    }
}

struct Work {
    /// Taken (and let go) on the worker thread, so `close` never waits for the main thread.
    db: Option<Arc<Embedded>>,
    method: String,
    target: String,
    body: String,
    out: String,
    deferred: *mut c_void,
    work: *mut c_void,
}

unsafe extern "C" fn execute(_env: Env, data: *mut c_void) {
    let w = &mut *(data as *mut Work);
    if let Some(h) = w.db.take() {
        w.out = embedded_call(&h, &w.method, &w.target, &w.body);
    }
}

unsafe extern "C" fn complete(env: Env, status: Status, data: *mut c_void) {
    let w = Box::from_raw(data as *mut Work);
    let Some(a) = napi() else { return };
    if status == 0 {
        (a.resolve_deferred)(env, w.deferred, js_text(a, env, &w.out));
    } else {
        let mut e = null_mut();
        (a.create_error)(env, null_mut(), js_text(a, env, "the call was cancelled"), &mut e);
        (a.reject_deferred)(env, w.deferred, e);
    }
    (a.delete_async_work)(env, w.work);
}

unsafe extern "C" fn js_call_async(env: Env, info: Info) -> Val {
    let Some(a) = napi() else { return null_mut() };
    let (h, method, target, body) = match request(a, env, info) {
        Ok(r) => r,
        Err(e) => return throw(a, env, e),
    };
    let (mut deferred, mut promise) = (null_mut(), null_mut());
    if (a.create_promise)(env, &mut deferred, &mut promise) != 0 {
        return throw(a, env, "cannot create a promise");
    }
    let w = Box::into_raw(Box::new(Work { db: Some(h), method, target, body, out: String::new(), deferred, work: null_mut() }));
    let name = js_text(a, env, "strata");
    if (a.create_async_work)(env, null_mut(), name, execute, complete, w as *mut c_void, &mut (*w).work) != 0 {
        drop(Box::from_raw(w));
        return throw(a, env, "cannot queue the call");
    }
    (a.queue_async_work)(env, (*w).work);
    promise
}

unsafe extern "C" fn js_close(env: Env, info: Info) -> Val {
    let Some(a) = napi() else { return null_mut() };
    let [id, ..] = args(a, env, info);
    let Some(id) = number(a, env, id).filter(|x| *x >= 0.0 && x.fract() == 0.0) else { return null_mut() };
    let taken = DBS.lock().unwrap_or_else(|p| p.into_inner()).get_mut(id as usize).and_then(|x| x.take());
    let Some(mut h) = taken else { return null_mut() };
    // Calls still running on worker threads hold the database; wait for them to finish.
    let t = Instant::now();
    loop {
        match Arc::try_unwrap(h) {
            Ok(e) => {
                embedded_close(e);
                return null_mut();
            }
            Err(back) if t.elapsed() < Duration::from_secs(60) => {
                h = back;
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => return throw(a, env, "close: calls on this database did not finish within 60 s"),
        }
    }
}

/// Called by Node when it loads the addon.
///
/// # Safety
/// Only Node calls this, with a valid environment and exports object.
#[no_mangle]
pub unsafe extern "C" fn napi_register_module_v1(env: Env, exports: Val) -> Val {
    let Some(a) = napi() else { return exports };
    let fns: [(&str, Callback); 4] = [("open\0", js_open), ("call\0", js_call), ("callAsync\0", js_call_async), ("close\0", js_close)];
    for (name, f) in fns {
        let mut v = null_mut();
        if (a.create_function)(env, name.as_ptr() as *const c_char, name.len() - 1, f, null_mut(), &mut v) == 0 {
            (a.set_named_property)(env, exports, name.as_ptr() as *const c_char, v);
        }
    }
    exports
}
