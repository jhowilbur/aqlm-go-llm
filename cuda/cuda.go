// Package cuda drives an NVIDIA GPU from pure Go: it loads the CUDA driver library
// (libcuda.so) at run time with purego, so no cgo and no CUDA toolkit are needed.
// Kernels are PTX text, which the driver compiles for the installed GPU.
package cuda

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

type result int32

var (
	cuInit                   func(flags uint32) result
	cuDeviceGet              func(dev *int32, ordinal int32) result
	cuDeviceGetName          func(name *byte, n int32, dev int32) result
	cuDevicePrimaryCtxRetain func(ctx *uintptr, dev int32) result
	cuCtxSetCurrent          func(ctx uintptr) result
	cuCtxSynchronize         func() result
	cuModuleLoadDataEx       func(mod *uintptr, image *byte, n uint32, opts *int32, vals *uintptr) result
	cuModuleGetFunction      func(fn *uintptr, mod uintptr, name *byte) result
	cuMemAlloc               func(ptr *uintptr, size uintptr) result
	cuMemFree                func(ptr uintptr) result
	cuMemcpyHtoD             func(dst uintptr, src unsafe.Pointer, n uintptr) result
	cuMemcpyDtoH             func(dst unsafe.Pointer, src uintptr, n uintptr) result
	cuMemGetInfo             func(free, total *uintptr) result
	cuLaunchKernel           func(fn uintptr, gx, gy, gz, bx, by, bz uint32, shared uint32, stream uintptr, params *unsafe.Pointer, extra uintptr) result
	cuGetErrorString         func(r result, s **byte) result
	cuPrimaryCtxSetFlags     func(dev int32, flags uint32) result
	cuMemAllocHost           func(pp *unsafe.Pointer, size uintptr) result
	cuMemFreeHost            func(p unsafe.Pointer) result
	cuMemcpyHtoDAsync        func(dst uintptr, src unsafe.Pointer, n uintptr, stream uintptr) result
	cuMemcpyDtoHAsync        func(dst unsafe.Pointer, src uintptr, n uintptr, stream uintptr) result
	cuStreamSynchronize      func(stream uintptr) result
	cuMemcpyDtoDAsync        func(dst, src uintptr, n uintptr, stream uintptr) result
	cuEventCreate            func(ev *uintptr, flags uint32) result
	cuEventRecord            func(ev uintptr, stream uintptr) result
	cuEventSynchronize       func(ev uintptr) result
	cuEventElapsedTime       func(ms *float32, start, end uintptr) result
	loadOnce                 sync.Once
	loadErr                  error
)

var libPaths = []string{"libcuda.so.1", "libcuda.so", "/usr/lib64/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"}

func load() error {
	loadOnce.Do(func() {
		var lib uintptr
		var err error
		for _, p := range libPaths {
			lib, err = purego.Dlopen(p, purego.RTLD_NOW|purego.RTLD_GLOBAL)
			if err == nil {
				break
			}
		}
		if err != nil {
			loadErr = fmt.Errorf("cuda: cannot load the NVIDIA driver library: %w", err)
			return
		}
		reg := func(fn any, name string) {
			purego.RegisterLibFunc(fn, lib, name)
		}
		reg(&cuInit, "cuInit")
		reg(&cuDeviceGet, "cuDeviceGet")
		reg(&cuDeviceGetName, "cuDeviceGetName")
		reg(&cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain")
		reg(&cuCtxSetCurrent, "cuCtxSetCurrent")
		reg(&cuCtxSynchronize, "cuCtxSynchronize")
		reg(&cuModuleLoadDataEx, "cuModuleLoadDataEx")
		reg(&cuModuleGetFunction, "cuModuleGetFunction")
		reg(&cuMemAlloc, "cuMemAlloc_v2")
		reg(&cuMemFree, "cuMemFree_v2")
		reg(&cuMemcpyHtoD, "cuMemcpyHtoD_v2")
		reg(&cuMemcpyDtoH, "cuMemcpyDtoH_v2")
		reg(&cuMemGetInfo, "cuMemGetInfo_v2")
		reg(&cuLaunchKernel, "cuLaunchKernel")
		reg(&cuGetErrorString, "cuGetErrorString")
		reg(&cuPrimaryCtxSetFlags, "cuDevicePrimaryCtxSetFlags_v2")
		reg(&cuMemAllocHost, "cuMemAllocHost_v2")
		reg(&cuMemFreeHost, "cuMemFreeHost")
		reg(&cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2")
		reg(&cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2")
		reg(&cuStreamSynchronize, "cuStreamSynchronize")
		reg(&cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2")
		reg(&cuEventCreate, "cuEventCreate")
		reg(&cuEventRecord, "cuEventRecord")
		reg(&cuEventSynchronize, "cuEventSynchronize")
		reg(&cuEventElapsedTime, "cuEventElapsedTime_v2")
	})
	return loadErr
}

func check(op string, r result) error {
	if r == 0 {
		return nil
	}
	msg := "unknown error"
	var s *byte
	if cuGetErrorString(r, &s) == 0 && s != nil {
		msg = cString(s)
	}
	return fmt.Errorf("cuda: %s: %s (%d)", op, msg, r)
}

func cString(p *byte) string {
	var b []byte
	for ptr := unsafe.Pointer(p); *(*byte)(ptr) != 0; ptr = unsafe.Add(ptr, 1) {
		b = append(b, *(*byte)(ptr))
	}
	return string(b)
}

func cBytes(s string) []byte { return append([]byte(s), 0) }

// Device is a GPU with its primary context. Every call locks the calling goroutine to its
// OS thread and makes the context current there, so a Device can be used from any goroutine;
// calls are serialized.
type Device struct {
	mu   sync.Mutex
	ctx  uintptr
	Name string
	Runs int64 // calls that took the device lock (each is one host round trip or more)

	// GPUTime, when Profile is set, accumulates the device time of each Run's queued work
	// (from its first to its last queued operation; makes every Run synchronous).
	Profile bool
	GPUTime float64            // milliseconds
	Label   string             // the caller's name for the next Runs, for GPUBy
	GPUBy   map[string]float64 // GPUTime by Label

	// KernelProf times every launch on its own (it serializes them): KernelBy sums the device
	// milliseconds by kernel name and grid width ("name/gridX"), KernelN counts the launches.
	KernelProf bool
	KernelBy   map[string]float64
	KernelN    map[string]int
	kev        [2]uintptr
	CallsBy    map[string]int // Runs by Label (when profiling)
	ev         [2]uintptr
}

// Launches counts kernel launches (for profiling; not synchronized beyond the device lock).
var Launches int64

// Open initializes the driver and returns GPU number ordinal.
func Open(ordinal int) (*Device, error) {
	if err := load(); err != nil {
		return nil, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := check("cuInit", cuInit(0)); err != nil {
		return nil, err
	}
	var dev int32
	if err := check("cuDeviceGet", cuDeviceGet(&dev, int32(ordinal))); err != nil {
		return nil, err
	}
	name := make([]byte, 256)
	if err := check("cuDeviceGetName", cuDeviceGetName(&name[0], int32(len(name)), dev)); err != nil {
		return nil, err
	}
	d := &Device{Name: cString(&name[0])}
	// spin while waiting for the GPU: the decode loop makes hundreds of short synchronous calls
	// per token, and yielding the thread on each wait costs more than the kernels themselves
	// (fails harmlessly if the context is already active)
	cuPrimaryCtxSetFlags(dev, 1 /* CU_CTX_SCHED_SPIN */)
	if err := check("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain(&d.ctx, dev)); err != nil {
		return nil, err
	}
	return d, nil
}

// do runs fn with the device context current on a locked OS thread.
func (d *Device) do(fn func() error) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.Runs++
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := check("cuCtxSetCurrent", cuCtxSetCurrent(d.ctx)); err != nil {
		return err
	}
	if !d.Profile {
		return fn()
	}
	if d.ev[0] == 0 {
		cuEventCreate(&d.ev[0], 0)
		cuEventCreate(&d.ev[1], 0)
	}
	cuEventRecord(d.ev[0], 0)
	err := fn()
	cuEventRecord(d.ev[1], 0)
	cuEventSynchronize(d.ev[1])
	var ms float32
	if cuEventElapsedTime(&ms, d.ev[0], d.ev[1]) == 0 {
		d.GPUTime += float64(ms)
		if d.GPUBy == nil {
			d.GPUBy, d.CallsBy = map[string]float64{}, map[string]int{}
		}
		d.GPUBy[d.Label] += float64(ms)
		d.CallsBy[d.Label]++
	}
	return err
}

// MemInfo returns free and total device memory in bytes.
func (d *Device) MemInfo() (free, total uint64, err error) {
	err = d.do(func() error {
		var f, t uintptr
		if err := check("cuMemGetInfo", cuMemGetInfo(&f, &t)); err != nil {
			return err
		}
		free, total = uint64(f), uint64(t)
		return nil
	})
	return
}

// Buffer is device memory.
type Buffer struct {
	Ptr  uintptr
	Size int
}

// Alloc allocates n bytes of device memory.
func (d *Device) Alloc(n int) (*Buffer, error) {
	b := &Buffer{Size: n}
	err := d.do(func() error { return check("cuMemAlloc", cuMemAlloc(&b.Ptr, uintptr(n))) })
	if err != nil {
		return nil, err
	}
	return b, nil
}

// Free releases b.
func (d *Device) Free(b *Buffer) error {
	if b == nil || b.Ptr == 0 {
		return nil
	}
	err := d.do(func() error { return check("cuMemFree", cuMemFree(b.Ptr)) })
	b.Ptr = 0
	return err
}

// Upload copies src into b at byte offset off.
func Upload[T any](d *Device, b *Buffer, off int, src []T) error {
	if len(src) == 0 {
		return nil
	}
	n := len(src) * int(unsafe.Sizeof(src[0]))
	if off+n > b.Size {
		return errors.New("cuda: upload past the end of the buffer")
	}
	return d.do(func() error {
		return check("cuMemcpyHtoD", cuMemcpyHtoD(b.Ptr+uintptr(off), unsafe.Pointer(&src[0]), uintptr(n)))
	})
}

// Download copies len(dst) elements from b at byte offset off into dst.
func Download[T any](d *Device, b *Buffer, off int, dst []T) error {
	if len(dst) == 0 {
		return nil
	}
	n := len(dst) * int(unsafe.Sizeof(dst[0]))
	if off+n > b.Size {
		return errors.New("cuda: download past the end of the buffer")
	}
	return d.do(func() error {
		return check("cuMemcpyDtoH", cuMemcpyDtoH(unsafe.Pointer(&dst[0]), b.Ptr+uintptr(off), uintptr(n)))
	})
}

// HostBuffer is page-locked host memory: copies from and to it are DMA transfers that can run
// asynchronously with kernels.
type HostBuffer struct {
	Ptr  unsafe.Pointer
	Size int
}

// AllocHost allocates n bytes of page-locked host memory.
func (d *Device) AllocHost(n int) (*HostBuffer, error) {
	h := &HostBuffer{Size: n}
	err := d.do(func() error { return check("cuMemAllocHost", cuMemAllocHost(&h.Ptr, uintptr(n))) })
	if err != nil {
		return nil, err
	}
	return h, nil
}

// F32 views the buffer as float32s.
func (h *HostBuffer) F32() []float32 { return unsafe.Slice((*float32)(h.Ptr), h.Size/4) }

// Bytes views the buffer as bytes.
func (h *HostBuffer) Bytes() []byte { return unsafe.Slice((*byte)(h.Ptr), h.Size) }

// Run calls fn with the device locked and its context current on this OS thread. Inside fn,
// use only the *Locked functions, which queue work on the default stream without locking.
func (d *Device) Run(fn func() error) error { return d.do(fn) }

// CopyHtoDLocked queues a copy of n bytes from h (at hoff) to b (at off).
func CopyHtoDLocked(b *Buffer, off int, h *HostBuffer, hoff, n int) error {
	if off+n > b.Size || hoff+n > h.Size {
		return errors.New("cuda: async upload out of range")
	}
	return check("cuMemcpyHtoDAsync", cuMemcpyHtoDAsync(b.Ptr+uintptr(off), unsafe.Add(h.Ptr, hoff), uintptr(n), 0))
}

// CopyDtoHLocked queues a copy of n bytes from b (at off) to h (at hoff).
func CopyDtoHLocked(h *HostBuffer, hoff int, b *Buffer, off, n int) error {
	if off+n > b.Size || hoff+n > h.Size {
		return errors.New("cuda: async download out of range")
	}
	return check("cuMemcpyDtoHAsync", cuMemcpyDtoHAsync(unsafe.Add(h.Ptr, hoff), b.Ptr+uintptr(off), uintptr(n), 0))
}

// CopyDtoDLocked queues a device-to-device copy of n bytes on the default stream.
func CopyDtoDLocked(dst *Buffer, doff int, src *Buffer, soff, n int) error {
	return check("cuMemcpyDtoDAsync", cuMemcpyDtoDAsync(dst.Ptr+uintptr(doff), src.Ptr+uintptr(soff), uintptr(n), 0))
}

// SyncLocked waits for the default stream.
func SyncLocked() error { return check("cuStreamSynchronize", cuStreamSynchronize(0)) }

// Event marks a point in the default stream, so the host can wait for the work queued before it
// while later work keeps running.
type Event struct{ ev uintptr }

// NewEvent makes an event without timing (cheaper to record and wait on).
func (d *Device) NewEvent() (*Event, error) {
	e := &Event{}
	const disableTiming = 2 // CU_EVENT_DISABLE_TIMING
	if err := d.do(func() error { return check("cuEventCreate", cuEventCreate(&e.ev, disableTiming)) }); err != nil {
		return nil, err
	}
	return e, nil
}

// RecordLocked marks the current end of the default stream (inside Device.Run).
func (e *Event) RecordLocked() error { return check("cuEventRecord", cuEventRecord(e.ev, 0)) }

// WaitLocked blocks until the work queued before the last RecordLocked is done (inside Device.Run).
func (e *Event) WaitLocked() error {
	return check("cuEventSynchronize", cuEventSynchronize(e.ev))
}

// Module is compiled PTX.
type Module struct {
	d   *Device
	mod uintptr
}

// Function is a kernel entry point.
type Function struct {
	d    *Device
	fn   uintptr
	name string
}

// LoadPTX compiles PTX source for the device.
func (d *Device) LoadPTX(ptx string) (*Module, error) {
	m := &Module{d: d}
	src := cBytes(ptx)
	err := d.do(func() error {
		const (
			optErrBuf     = 5 // CU_JIT_ERROR_LOG_BUFFER
			optErrBufSize = 6 // CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
		)
		logBuf := make([]byte, 8192)
		opts := []int32{optErrBuf, optErrBufSize}
		vals := []uintptr{uintptr(unsafe.Pointer(&logBuf[0])), uintptr(len(logBuf))}
		r := cuModuleLoadDataEx(&m.mod, &src[0], uint32(len(opts)), &opts[0], &vals[0])
		runtime.KeepAlive(logBuf)
		if r != 0 {
			return fmt.Errorf("%w\n%s", check("cuModuleLoadDataEx", r), cString(&logBuf[0]))
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return m, nil
}

// Function looks up a kernel by name.
func (m *Module) Function(name string) (*Function, error) {
	f := &Function{d: m.d, name: name}
	n := cBytes(name)
	err := m.d.do(func() error { return check("cuModuleGetFunction "+name, cuModuleGetFunction(&f.fn, m.mod, &n[0])) })
	if err != nil {
		return nil, err
	}
	return f, nil
}

// Launch runs the kernel on the default stream. Each arg must be a uintptr (device pointer),
// int32, uint32, uint64 or float32.
func (f *Function) Launch(grid, block [3]uint32, shared uint32, args ...any) error {
	return f.d.do(func() error { return f.LaunchLocked(grid, block, shared, args...) })
}

// LaunchLocked is Launch for use inside Device.Run.
func (f *Function) LaunchLocked(grid, block [3]uint32, shared uint32, args ...any) error {
	// the driver reads each parameter through a pointer, so keep every value in its own slot
	var vals [16]uint64
	var ptrs [16]unsafe.Pointer
	if len(args) > len(vals) {
		return fmt.Errorf("cuda: too many kernel arguments (%d)", len(args))
	}
	for i, a := range args {
		p := unsafe.Pointer(&vals[i])
		switch v := a.(type) {
		case uintptr:
			*(*uintptr)(p) = v
		case int32:
			*(*int32)(p) = v
		case uint32:
			*(*uint32)(p) = v
		case uint64:
			*(*uint64)(p) = v
		case float32:
			*(*float32)(p) = v
		case int:
			*(*int32)(p) = int32(v)
		default:
			return fmt.Errorf("cuda: unsupported kernel argument type %T", a)
		}
		ptrs[i] = p
	}
	Launches++
	d := f.d
	if d.KernelProf {
		if d.kev[0] == 0 {
			cuEventCreate(&d.kev[0], 0)
			cuEventCreate(&d.kev[1], 0)
		}
		cuEventRecord(d.kev[0], 0)
	}
	r := cuLaunchKernel(f.fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared, 0, &ptrs[0], 0)
	runtime.KeepAlive(&vals)
	if d.KernelProf && r == 0 {
		cuEventRecord(d.kev[1], 0)
		cuEventSynchronize(d.kev[1])
		var ms float32
		if cuEventElapsedTime(&ms, d.kev[0], d.kev[1]) == 0 {
			if d.KernelBy == nil {
				d.KernelBy, d.KernelN = map[string]float64{}, map[string]int{}
			}
			k := fmt.Sprintf("%s/%d", f.name, grid[0])
			d.KernelBy[k] += float64(ms)
			d.KernelN[k]++
		}
	}
	return check("cuLaunchKernel", r)
}

// Sync waits for all queued work.
func (d *Device) Sync() error {
	return d.do(func() error { return check("cuCtxSynchronize", cuCtxSynchronize()) })
}
