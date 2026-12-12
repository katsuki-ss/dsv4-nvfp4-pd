/* Fast host launcher for two specific SM90 Triton kernels. Tensor storage ownership
   stays with PyTorch. Kernel handles stay owned by a strongly referenced CompiledKernel. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda.h>
#include <stdint.h>

#define MAX_DECODE_BATCH 32

typedef struct {
    CUfunction partial;
    CUfunction merge;
    unsigned p_shared;
    unsigned m_shared;
    unsigned splits;
} Plan;

static PyObject *ptr_name;

static void destroy_plan(PyObject *capsule) {
    PyMem_Free(PyCapsule_GetPointer(capsule, "v2_dispatch.Plan"));
}

static PyObject *create_plan(PyObject *self, PyObject *args) {
    unsigned long long pf, mf;
    unsigned ps, ms, splits;
    if (!PyArg_ParseTuple(args, "KKIII", &pf, &mf, &ps, &ms, &splits)) return NULL;
    if (!pf || !mf || splits != 20) {
        PyErr_SetString(PyExc_ValueError, "invalid split-attention launch plan"); return NULL;
    }
    Plan *plan=PyMem_Malloc(sizeof(*plan));
    if (!plan) return PyErr_NoMemory();
    *plan=(Plan){(CUfunction)(uintptr_t)pf, (CUfunction)(uintptr_t)mf, ps, ms, splits};
    return PyCapsule_New(plan, "v2_dispatch.Plan", destroy_plan);
}

static PyObject *error_cuda(CUresult result) {
    const char *message=NULL;
    cuGetErrorString(result, &message);
    return PyErr_Format(PyExc_RuntimeError, "split-attention CUDA launch failed (%d): %s",
                        result, message ? message : "unknown");
}

/* Python vectorcall passes plan, batch, stream, then the 13 actual tensor objects.
   Runtime pointers (q,out,new metadata) are looked up on every invocation. */
static PyObject *launch(PyObject *self, PyObject *const *args, Py_ssize_t argc) {
    if (argc != 16) return PyErr_Format(PyExc_TypeError, "expected 16 arguments, got %zd", argc);
    Plan *plan=PyCapsule_GetPointer(args[0], "v2_dispatch.Plan");
    if (!plan) return NULL;
    long batch=PyLong_AsLong(args[1]);
    CUstream stream=(CUstream)(uintptr_t)PyLong_AsUnsignedLongLong(args[2]);
    if (PyErr_Occurred()) return NULL;
    if (batch < 1 || batch > MAX_DECODE_BATCH) {
        PyErr_SetString(PyExc_ValueError, "unsupported batch"); return NULL;
    }
    CUdeviceptr ptrs[13];
    for (int i=0; i<13; ++i) {
        PyObject *value=PyObject_CallMethodNoArgs(args[i+3], ptr_name);
        if (!value) return NULL;
        ptrs[i]=(CUdeviceptr)PyLong_AsUnsignedLongLong(value);
        Py_DECREF(value);
        if (PyErr_Occurred()) return NULL;
        if (!ptrs[i]) { PyErr_SetString(PyExc_ValueError, "empty tensor"); return NULL; }
    }
    /* Triton may append null globals/profiling scratch arguments. Build validates
       the generated PTX declaration and rejects nonzero scratch metadata. */
    CUdeviceptr zero=0;
    void *pa[13]={&ptrs[0],&ptrs[1],&ptrs[2],&ptrs[3],&ptrs[4],&ptrs[5],
                  &ptrs[6],&ptrs[7],&ptrs[8],&ptrs[9],&ptrs[10],&zero,&zero};
    void *ma[6]={&ptrs[9],&ptrs[10],&ptrs[11],&ptrs[12],&zero,&zero};
    CUresult rc=cuLaunchKernel(plan->partial, (unsigned)batch,2,plan->splits,128,1,1,
                                plan->p_shared, stream, pa,NULL);
    if (rc != CUDA_SUCCESS) return error_cuda(rc);
    rc=cuLaunchKernel(plan->merge,(unsigned)batch,32,4,128,1,1,plan->m_shared,
                      stream,ma,NULL);
    if (rc != CUDA_SUCCESS) return error_cuda(rc);
    Py_RETURN_NONE;
}

static PyMethodDef methods[]={
    {"create_plan",create_plan,METH_VARARGS,NULL},
    {"launch",(PyCFunction)(void(*)(void))launch,METH_FASTCALL,NULL},
    {NULL,NULL,0,NULL}
};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"v2_dispatch",NULL,-1,methods};

PyMODINIT_FUNC PyInit_v2_dispatch(void) {
    ptr_name=PyUnicode_InternFromString("data_ptr");
    if (!ptr_name) return NULL;
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    if (PyModule_AddIntConstant(m, "MAX_DECODE_BATCH", MAX_DECODE_BATCH) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
