#include "Cell.h"

#include "DatabaseClass.h"
#include "Geometry.h"
#include "Net.h"
#include "Pin.h"
#include "common/lib/Liberty.h"

#include <algorithm>

using namespace db;

/***** Cell *****/

Cell::~Cell() {
    for (Pin* pin : _pins) {
        delete pin;
    }
    _pins.clear();
}

Pin* Cell::pin(const string& name) const {
    for (Pin* pin : _pins) {
        if (pin->type->name() == name) {
            return pin;
        }
    }
    return nullptr;
}

void Cell::ctype(CellType* t) {
    if (!t) {
        return;
    }
    if (_type) {
        logger.error("type of cell %s already set", _name.c_str());
        return;
    }
    _type = t;
    ++(_type->usedCount);
    _pins.resize(_type->pins.size(), nullptr);
    for (unsigned i = 0; i != _pins.size(); ++i) {
        _pins[i] = new Pin(this, i);
    }
}

void Cell::updateCellType(CellType* t) {
    if (!t || _type == t) {
        return;
    }
    if (!_type) {
        ctype(t);
        return;
    }
    if (_type->usedCount > 0) {
        --(_type->usedCount);
    }
    ++(t->usedCount);

    std::vector<Pin*> old_pins = std::move(_pins);
    std::vector<Pin*> new_pins(t->pins.size(), nullptr);
    for (unsigned i = 0; i != new_pins.size(); ++i) {
        PinType* target_type = t->pins[i];
        Pin* matched = nullptr;
        for (Pin*& old_pin : old_pins) {
            if (old_pin && old_pin->type && old_pin->type->name() == target_type->name()) {
                matched = old_pin;
                old_pin = nullptr;
                break;
            }
        }
        if (matched) {
            matched->type = target_type;
            matched->parentCellPinId = static_cast<int>(i);
            new_pins[i] = matched;
        } else {
            new_pins[i] = new Pin(this, i);
        }
    }
    for (Pin* leftover : old_pins) {
        if (!leftover) continue;
        if (leftover->net) {
            auto& npins = leftover->net->pins;
            npins.erase(std::remove(npins.begin(), npins.end(), leftover), npins.end());
        }
        delete leftover;
    }
    _type = t;
    _pins = std::move(new_pins);
}

int Cell::lx() const { return _lx; }
int Cell::ly() const { return _ly; }
int Cell::orient() const { return _orient; }

bool Cell::placed() const { return (lx() != INT_MIN) && (ly() != INT_MIN); }
// int Cell::siteWidth() const { return width() / database.siteW; }
// int Cell::siteHeight() const { return height() / database.siteH; }

void Cell::place(int x, int y) {
    if (_fixed) {
        logger.warning("moving fixed cell %s to (%d,%d)", _name.c_str(), x, y);
    }
    _lx = x;
    _ly = y;
}

void Cell::place(int x, int y, int orient) {
    if (_fixed) {
        logger.warning("moving fixed cell %s to (%d,%d)", _name.c_str(), x, y);
    }
    _lx = x;
    _ly = y;
    _orient = orient;
}

void Cell::unplace() {
    if (_fixed) {
        logger.warning("unplace fixed cell %s", _name.c_str());
    }
    _lx = _ly = INT_MIN;
    _orient = -1;
}

/***** Cell Type *****/

CellType::~CellType() {
    for (PinType* pin : pins) {
        delete pin;
    }
}

PinType* CellType::addPin(const string& name, const char direction, const char type) {
    PinType* newpintype = new PinType(name, direction, type);
    pins.push_back(newpintype);
    return newpintype;
}

PinType* CellType::getPin(string& name) {
    for (int i = 0; i < (int)pins.size(); i++) {
        if (pins[i]->name() == name) {
            return pins[i];
        }
    }
    return nullptr;
}

void CellType::setOrigin(int x, int y) {
    _originX = x;
    _originY = y;
}

bool CellType::operator==(const CellType& r) const {
    if (width != r.width || height != r.height) {
        return false;
    } else if (_originX != r.originX() || _originY != r.originY() || _symmetry != r.symmetry() ||
               pins.size() != r.pins.size()) {
        return false;
    } else if (edgetypeL != r.edgetypeL || edgetypeR != r.edgetypeR) {
        return false;
    } else {
        //  return PinType::comparePin(pins, r.pins);
        for (unsigned i = 0; i != pins.size(); ++i) {
            if (*pins[i] != *r.pins[i]) {
                return false;
            }
        }
    }
    return true;
}
