/* Shared declarations of the extension: types and tables, no function bodies. */
#ifndef OSPREY_MODULE_H
#define OSPREY_MODULE_H
#define PY_SSIZE_T_CLEAN
/* The floor is Python 3.12: the stable ABI of that version, nothing newer. */
#define Py_LIMITED_API 0x030C0000
/* Python.h comes first and alone: it states the system feature level, which the first standard
 * header fixes. The empty line keeps the formatter from sorting it below the others. */
#include <Python.h>

#include "osprey.h"
#include "raptor_ir.h"

typedef struct {
    PyObject_HEAD rx_ctx* c;
} Ctx;
typedef struct {
    PyObject_HEAD Ctx* ctx;
    rx_node h;
} Node;

extern PyTypeObject* osprey_node_type;
/* Makes the exception classes of the three kinds of refusal and adds them to the module (defined in
 * the generated code). */
int osprey_add_errors(PyObject* module);
/* Adds the door's types and constants (door.c); after osprey_add_errors. */
int osprey_add_door(PyObject* module);
extern PyMethodDef osprey_ctx_methods[];
extern PyMethodDef osprey_node_methods[];
extern PyGetSetDef osprey_node_getset[];
#endif
